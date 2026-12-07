import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import mlflow
import tensorflow as tf
from tensorflow import keras

from utils.device_utils import (
    get_strategy,
    init_tpu_strategy,
    is_tpu_available,
    setup_device_strategy,
)


def is_kaggle() -> bool:
    """Check if running inside a Kaggle notebook or script environment."""
    if (
        "KAGGLE_KERNEL_RUN_TYPE" in os.environ
        or "KAGGLE_URL_BASE" in os.environ
        or "KAGGLE_DATA_PROXY_TOKEN" in os.environ
        or Path("/kaggle").exists()
    ):
        return True
    try:
        import kaggle_secrets  # noqa: F401

        return True
    except ImportError:
        return False


def is_colab() -> bool:
    """Check if running inside Google Colab environment."""
    if (
        "COLAB_GPU" in os.environ
        or "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_TPU_ADDR" in os.environ
        or "GCS_READ_CACHE" in os.environ
    ):
        return True
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def get_tracking_uri(
    mlflow_params: dict | None = None, default: str = "http://localhost:5000"
) -> str:
    """Resolve MLflow tracking URI (env MLFLOW_TRACKING_URI > params.yaml > default)."""
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    if mlflow_params is None:
        from utils.params import load_params

        mlflow_params = load_params("mlflow")
    return mlflow_params.get("tracking_uri") or default


def init_mlflow(
    mlflow_params: dict | None = None,
    experiment_name: str | None = None,
) -> str:
    """
    Initialize MLflow tracking URI and optional experiment from params.yaml
    or environment variables (MLFLOW_TRACKING_URI).
    """
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "120")
    os.environ.setdefault("MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT", "600")

    if mlflow_params is None:
        try:
            from utils.params import load_params

            mlflow_params = load_params("mlflow")
        except Exception:
            mlflow_params = {}

    tracking_uri = get_tracking_uri(mlflow_params)
    mlflow.set_tracking_uri(tracking_uri)

    if experiment_name:
        mlflow.set_experiment(experiment_name)

    return tracking_uri



def write_model_report(
    path: str | Path,
    model_name: str,
    model: keras.Model,
    sections: dict,
    parameter_counts: dict | None = None,
) -> Path:
    """Write a reproducible text report for a trained model configuration."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    summary_lines = []
    model.summary(print_fn=summary_lines.append)
    counts = parameter_counts or {
        "total_parameters": int(model.count_params()),
        "trainable_parameters": int(
            sum(int(weight.numpy().size) for weight in model.trainable_weights)
        ),
        "non_trainable_parameters": int(
            sum(int(weight.numpy().size) for weight in model.non_trainable_weights)
        ),
    }

    lines = [
        f"Model report: {model_name}",
        "=" * 80,
        "",
        "Configuration",
        "-------------",
        json.dumps(sections, indent=2, sort_keys=True, default=str),
        "",
        "Parameter counts",
        "----------------",
        json.dumps(counts, indent=2, sort_keys=True),
        "",
        "Keras model summary",
        "-------------------",
        *summary_lines,
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def log_artifact_organized(path: str | Path, artifact_dir: str | None = None):
    """Log an artifact under a consistent MLflow folder."""
    path = Path(path)
    if artifact_dir is None:
        name = path.name
        if path.suffix == ".keras":
            artifact_dir = "models"
        elif "norm_stats" in name:
            artifact_dir = "preprocessing"
        elif "confusion_matrix" in name:
            artifact_dir = "figures/confusion_matrices"
        elif "classification_report" in name:
            artifact_dir = "reports"
        elif "best_training_metrics" in name:
            artifact_dir = "metrics"
        else:
            artifact_dir = "artifacts"
    mlflow.log_artifact(str(path), artifact_path=artifact_dir)


class MlflowEpochLogger(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if not logs:
            return

        clean_logs = {k: float(v) for k, v in logs.items() if v is not None}

        mlflow.log_metrics(clean_logs, step=epoch)


class BestEpochMetrics(keras.callbacks.Callback):
    def __init__(self, output_path: str, monitor="val_f1_macro", mode="max"):
        super().__init__()
        self.output_path = Path(output_path)
        self.monitor = monitor
        self.mode = mode
        self.best_value = None
        self.best_epoch = None
        self.best_metrics = None

    def _is_better(self, value):
        if self.best_value is None:
            return True
        return (
            value > self.best_value if self.mode == "max" else value < self.best_value
        )

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        value = logs.get(self.monitor)
        if value is None or not self._is_better(float(value)):
            return
        self.best_value = float(value)
        self.best_epoch = int(epoch + 1)
        self.best_metrics = {
            key: float(metric_value)
            for key, metric_value in logs.items()
            if metric_value is not None
        }

    def on_train_end(self, logs=None):
        if self.best_metrics is None:
            return
        report = {
            "selection": {"monitor": self.monitor, "mode": self.mode},
            "best_epoch": self.best_epoch,
            "best_metrics": self.best_metrics,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(report, indent=2))
        if mlflow.active_run() is not None:
            for metric_name, metric_value in self.best_metrics.items():
                mlflow.log_metric(
                    f"{metric_name}_best",
                    metric_value,
                    step=self.best_epoch,
                )
            log_artifact_organized(self.output_path, "metrics")


def get_experiment_name(
    mlflow_params: dict | None = None, default: str = "canmirgu"
) -> str:
    """Resolve the single MLflow experiment name from params.yaml."""
    if mlflow_params is None:
        from utils.params import load_params

        mlflow_params = load_params("mlflow")
    return mlflow_params.get("experiment") or default


def _get_git_short_sha() -> str:
    """Return short git commit hash if available, otherwise 'nogit'."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
            or "nogit"
        )
    except Exception:
        return "nogit"


def generate_run_name(
    model_name: str,
    params: dict | None = None,
    is_federated: bool = False,
    style: str | None = None,
) -> str:
    """
    Generate a descriptive automatic MLflow run name.

    Supported `mlflow.run_name_style` values in params.yaml:
    - "descriptive" (default): e.g. fl_tct_ids_can-mirgu_r20-c5_20261207-1910
    - "compact":     e.g. fl_tct_ids_can-mirgu_20261207-1910
    - "hyperparam":  e.g. tct_ids_lr0.001_bs32_ep50_20261207-1910
    - "git":         e.g. fl_tct_ids_can-mirgu_a1b2c3d_20261207-1910
    """
    if params is None:
        from utils.params import load_params

        params = load_params()

    mlflow_cfg = params.get("mlflow", {})
    chosen_style = style or mlflow_cfg.get("run_name_style", "descriptive")

    dataset_cfg = params.get("dataset", {})
    dataset_name = str(dataset_cfg.get("name", "dataset")).lower().replace(" ", "-")
    split_cfg = params.get("split", {})
    train_cfg = params.get("training", {}).get(model_name, {})
    fl_cfg = params.get("federated", {})

    mode_prefix = "fl_" if is_federated else ""
    ts = datetime.now().strftime("%Y%m%d-%H%M")

    if chosen_style == "compact":
        return f"{mode_prefix}{model_name}_{dataset_name}_{ts}"

    if chosen_style == "hyperparam":
        lr = train_cfg.get("learning_rate", "na")
        bs = fl_cfg.get("batch_size") if is_federated else train_cfg.get("batch_size", "na")
        if is_federated:
            rounds = fl_cfg.get("num_rounds", "na")
            clients = fl_cfg.get("num_clients", "na")
            return f"fl_{model_name}_r{rounds}-c{clients}_bs{bs}_lr{lr}_{ts}"
        epochs = train_cfg.get("epochs", "na")
        return f"{model_name}_ep{epochs}_bs{bs}_lr{lr}_{ts}"

    if chosen_style == "git":
        sha = _get_git_short_sha()
        return f"{mode_prefix}{model_name}_{dataset_name}_{sha}_{ts}"

    # Default: "descriptive"
    if is_federated:
        rounds = fl_cfg.get("num_rounds", "?")
        clients = fl_cfg.get("num_clients", "?")
        local_ep = fl_cfg.get("local_epochs", "?")
        return f"fl_{model_name}_{dataset_name}_r{rounds}-c{clients}-ep{local_ep}_{ts}"

    strategy = split_cfg.get("strategy", "split")
    return f"{model_name}_{dataset_name}_{strategy}_{ts}"


def log_standard_params(
    model_name: str,
    model: keras.Model | None = None,
    params: dict | None = None,
    is_federated: bool = False,
    extra_params: dict | None = None,
) -> None:
    """Log consistent dataset, split, model, training, federated, and parameter count params to MLflow."""
    if params is None:
        from utils.params import load_params

        params = load_params()

    payload: dict = {"model_name": model_name}

    dataset_cfg = params.get("dataset", {})
    for key in ("name", "variant", "ingest_adapter"):
        if key in dataset_cfg and dataset_cfg[key] is not None:
            payload[f"dataset.{key}"] = dataset_cfg[key]

    for key, value in params.get("split", {}).items():
        payload[f"split.{key}"] = value

    for key, value in params.get("model", {}).get(model_name, {}).items():
        payload[f"model.{key}"] = value

    for key, value in params.get("training", {}).get(model_name, {}).items():
        payload[f"training.{key}"] = value

    if is_federated:
        payload["fl_strategy"] = "FedAvg"
        for key, value in params.get("federated", {}).items():
            payload[f"federated.{key}"] = value

    if model is not None:
        total_p = int(model.count_params())
        trainable_p = int(sum(int(w.numpy().size) for w in model.trainable_weights))
        non_trainable_p = int(
            sum(int(w.numpy().size) for w in model.non_trainable_weights)
        )
        payload["total_parameters"] = total_p
        payload["trainable_parameters"] = trainable_p
        payload["non_trainable_parameters"] = non_trainable_p

    if extra_params:
        payload.update(extra_params)

    clean_payload = {
        k: (str(v)[:500] if v is not None else "None")
        for k, v in payload.items()
    }
    mlflow.log_params(clean_payload)


def save_run_id(run_id: str, path: str) -> None:
    """Persist the active MLflow run ID for later use by evaluation scripts."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(run_id)


def load_run_id(path: str) -> str | None:
    """
    Load the persisted MLflow run ID for use by evaluation scripts.

    Returns
    -------
    str or None
        The run ID if the file exists, otherwise None.
    """
    p = Path(path)
    if not p.exists():
        return None
    return p.read_text().strip()
