"""Train the frame-level MLP baseline."""

import mlflow
from tensorflow import keras

from data.mlp_dataset import MLPCANDataset
from model.mlp import build_mlp
from utils.metrics import MacroF1Score, MacroPrecision, MacroRecall
from utils.mlflow_utils import (
    BestEpochMetrics,
    MlflowEpochLogger,
    init_mlflow,
    log_artifact_organized,
    save_run_id,
    setup_device_strategy,
    write_model_report,
    get_experiment_name,
    generate_run_name,
    get_tracking_uri,
)
from utils.params import load_params
from data.task import validate_experiment

init_mlflow()


# ==========================================================
# Load params.yaml
# ==========================================================

params = load_params()
dataset = params["dataset"]
task = validate_experiment(params, "mlp")
num_classes = task["num_classes"]
class_names = task["class_names"]
model_params = load_params("model.mlp")
training = load_params("training.mlp")
mlflow_params = load_params("mlflow")
stats_path = "checkpoints/mlp_norm_stats.json"
best_metrics_path = "reports/metrics/mlp_best_training_metrics.json"
report_path = "reports/model_summaries/mlp_model_report.txt"


# ==========================================================
# Dataset
# ==========================================================

train = MLPCANDataset(
    f"{dataset['processed_dir']}/train.parquet",
    stats_path,
    True,
    model_params["can_id_bits"],
    training["batch_size"],
    True,
)
val = MLPCANDataset(
    f"{dataset['processed_dir']}/val.parquet",
    stats_path,
    False,
    model_params["can_id_bits"],
    training["batch_size"],
)
has_validation = len(val.y) > 0
monitor = "val_f1_macro" if has_validation else "f1_macro"


# ==========================================================
# Model and build
# ==========================================================

strategy = setup_device_strategy()
with strategy.scope():
    model = build_mlp(train.input_dim, num_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(training["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            MacroPrecision(num_classes),
            MacroRecall(num_classes),
            MacroF1Score(num_classes),
        ],
    )
model.summary()
write_model_report(
    report_path,
    "mlp",
    model,
    {
        "dataset": dataset,
        "task": task,
        "split": params["split"],
        "model": model_params,
        "training": training,
        "input_dim": train.input_dim,
        "num_classes": num_classes,
    },
)


# ==========================================================
# MLflow tracking
# ==========================================================

mlflow.set_tracking_uri(get_tracking_uri(mlflow_params))
mlflow.set_experiment(get_experiment_name(mlflow_params))
with mlflow.start_run(run_name=generate_run_name("mlp")) as run:
    save_run_id(run.info.run_id, "checkpoints/mlp_mlflow_run_id.txt")
    mlflow.log_params({f"model.{key}": value for key, value in model_params.items()})
    mlflow.log_params({f"training.{key}": value for key, value in training.items()})
    log_artifact_organized(report_path, "reports/model_summaries")
    callbacks = [
            keras.callbacks.ModelCheckpoint(
                "checkpoints/mlp_best.keras",
                monitor=monitor,
                mode="max",
                save_best_only=True,
            ),
            # keras.callbacks.EarlyStopping(
            #    monitor=monitor,
            #    mode="max",
            #    patience=5,
            #    restore_best_weights=True,
            # ),
            BestEpochMetrics(best_metrics_path, monitor=monitor, mode="max"),
            MlflowEpochLogger(),
        ]
    fit_kwargs = {"epochs": training["epochs"], "callbacks": callbacks}
    if has_validation:
        fit_kwargs["validation_data"] = val.to_tf_dataset()
    model.fit(train.to_tf_dataset(), **fit_kwargs)
    model.save("checkpoints/mlp_final.keras")
    log_artifact_organized("checkpoints/mlp_best.keras")
    log_artifact_organized("checkpoints/mlp_final.keras")
    log_artifact_organized(stats_path)
    log_artifact_organized(best_metrics_path)
print("MLP training finished.")
