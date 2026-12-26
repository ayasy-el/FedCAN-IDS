"""Evaluate ablation variants (A, B, C) of the Hierarchical Transformer-GRU model."""

import argparse
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from pathlib import Path

import mlflow
import numpy as np
from tensorflow import keras

from data.task import validate_experiment
from data.transformer_gru_dataset import TransformerGRUDataset
from model.hierarchical_transformer_gru_ablation import (
    VALID_VARIANTS,
    AttentionPooling1D,
    CLSToken,
    ExtractCLS,
    NibbleFrameTokenizer,
    ablation_input_key,
    ablation_model_name,
    build_hierarchical_transformer_gru_ablation,
    normalize_variant,
    parameter_counts,
)
from utils.eval_reporting import (
    benchmark_inference_time_ms,
    build_evaluation_report,
    calculate_classification_metrics,
    calculate_confusion_matrix_counts,
    compute_model_complexity,
    load_best_training_metrics,
    log_evaluation_to_mlflow,
    save_confusion_matrix_figure,
    save_json_report,
    save_text_report,
    stratified_sample_indices,
)
from utils.metrics import MacroF1Score, MacroPrecision, MacroRecall
from utils.mlflow_utils import get_experiment_name, get_tracking_uri, init_mlflow, load_run_id
from utils.params import load_params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an ablation variant (A, B, or C) of hierarchical_transformer_gru."
    )
    parser.add_argument(
        "--variant",
        required=True,
        choices=list(VALID_VARIANTS) + [v.lower() for v in VALID_VARIANTS],
        help="Ablation variant: A (spatial only), B (spatial + sequential), C (engineered features + sequential).",
    )
    return parser.parse_args()


def _select_input_dataset(
    dataset: TransformerGRUDataset,
    input_key: str,
    indices: np.ndarray | None = None,
):
    return dataset.to_tf_dataset(indices).map(lambda x, y: (x[input_key], y))


def main() -> None:
    args = parse_args()
    variant = normalize_variant(args.variant)
    model_name = ablation_model_name(variant)
    input_key = ablation_input_key(variant)

    init_mlflow()

    # ==========================================================
    # Load params.yaml (reuses hierarchical_transformer_gru config for parity)
    # ==========================================================

    params = load_params()
    dataset_params = params["dataset"]
    task = validate_experiment(params, "hierarchical_transformer_gru")
    num_classes = task["num_classes"]
    split = params["split"]
    model_params = load_params("model.hierarchical_transformer_gru")
    training_params = load_params("training.hierarchical_transformer_gru")
    mlflow_params = load_params("mlflow")

    # ==========================================================
    # Configuration
    # ==========================================================

    window_size = int(split.get("window_size", 20))
    train_path = f"{dataset_params['processed_dir']}/train.parquet"
    test_path = f"{dataset_params['processed_dir']}/test.parquet"
    val_path = f"{dataset_params['processed_dir']}/val.parquet"
    model_path = f"checkpoints/{model_name}_best.keras"
    best_training_metrics_path = f"reports/metrics/{model_name}_best_training_metrics.json"
    run_id_path = f"checkpoints/{model_name}_mlflow_run_id.txt"
    class_names = task["class_names"]

    reports_metrics_dir = Path("reports/metrics")
    reports_figures_dir = Path("reports/figures")
    reports_metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_json_path = reports_metrics_dir / f"{model_name}_classification_report.json"
    metrics_text_path = reports_metrics_dir / f"{model_name}_classification_report.txt"
    train_cm_path = reports_figures_dir / f"{model_name}_train_confusion_matrix.png"
    val_cm_path = reports_figures_dir / f"{model_name}_val_confusion_matrix.png"
    test_cm_path = reports_figures_dir / f"{model_name}_test_confusion_matrix.png"

    mlflow.set_tracking_uri(get_tracking_uri(mlflow_params))
    mlflow.set_experiment(get_experiment_name(mlflow_params))

    # ==========================================================
    # Dataset
    # ==========================================================

    train_dataset = TransformerGRUDataset(
        train_path,
        window_size=window_size,
        rolling_w=model_params.get("rolling_w", 50),
        num_features=model_params.get("num_features", 5),
        batch_size=training_params["batch_size"],
        shuffle=False,
        random_seed=split.get("random_seed", 42),
        source_path=dataset_params["prepared_path"],
        label_rule=model_params.get("label_rule", "last_frame"),
    )
    val_dataset = TransformerGRUDataset(
        val_path,
        window_size=window_size,
        rolling_w=model_params.get("rolling_w", 50),
        num_features=model_params.get("num_features", 5),
        batch_size=training_params["batch_size"],
        shuffle=False,
        random_seed=split.get("random_seed", 42),
        source_path=dataset_params["prepared_path"],
        label_rule=model_params.get("label_rule", "last_frame"),
    )
    test_dataset = TransformerGRUDataset(
        test_path,
        window_size=window_size,
        rolling_w=model_params.get("rolling_w", 50),
        num_features=model_params.get("num_features", 5),
        batch_size=training_params["batch_size"],
        shuffle=False,
        random_seed=split.get("random_seed", 42),
        source_path=dataset_params["prepared_path"],
        label_rule=model_params.get("label_rule", "last_frame"),
    )

    # ==========================================================
    # Load model
    # ==========================================================

    custom_objects = {
        "CLSToken": CLSToken,
        "ExtractCLS": ExtractCLS,
        "NibbleFrameTokenizer": NibbleFrameTokenizer,
        "AttentionPooling1D": AttentionPooling1D,
    }

    try:
        model = keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False,
        )
    except Exception:
        model = build_hierarchical_transformer_gru_ablation(
            variant=variant,
            window_size=window_size,
            num_features=model_params.get("num_features", 5),
            num_classes=num_classes,
            d_model=model_params.get("d_model", 16),
            num_heads=model_params.get("num_heads", 2),
            dim_feedforward=model_params.get("dim_feedforward", 32),
            dropout=model_params.get("dropout", 0.2),
            gru_hidden_size=model_params.get("gru_hidden_size", 32),
        )
        model.load_weights(model_path)

    model.summary()
    model.compile(
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            MacroPrecision(num_classes),
            MacroRecall(num_classes),
            MacroF1Score(num_classes),
        ],
    )
    print(f"\nModel loaded successfully: {model_path}")

    # ==========================================================
    # Inference Latency & Model Complexity Benchmark
    # ==========================================================

    if len(test_dataset.y) > 0:
        tok, feat = test_dataset._window_at(0)
        sample_input = (
            np.expand_dims(tok, 0)
            if input_key == "tokens_input"
            else np.expand_dims(feat, 0)
        )
        mean_latency_ms = benchmark_inference_time_ms(
            model, sample_input, warmup=10, runs=100
        )
        print(f"\nSingle-sample inference time: {mean_latency_ms:.4f} ms/sample")
    else:
        mean_latency_ms = None

    complexity_metrics = compute_model_complexity(model, model_path=model_path)
    print(
        f"Model size: {complexity_metrics['model_size_mb']:.4f} MB | "
        f"Weights size: {complexity_metrics['weights_size_mb']:.4f} MB"
    )
    if complexity_metrics["flops"] is not None:
        print(f"FLOPs: {complexity_metrics['flops']:,}")

    # ==========================================================
    # Evaluate & Predict
    # ==========================================================

    test_tf = _select_input_dataset(test_dataset, input_key)
    test_results = model.evaluate(test_tf, verbose=1, return_dict=True)

    print("\nKeras evaluation on Test Set:")
    for name, value in test_results.items():
        print(f"  {name}: {value:.4f}")

    predictions = model.predict(test_tf, verbose=1)
    y_true = test_dataset.y
    y_pred = np.argmax(np.asarray(predictions), axis=-1)

    test_cm_counts = calculate_confusion_matrix_counts(y_true, y_pred, len(class_names))
    save_confusion_matrix_figure(
        test_cm_counts,
        test_cm_path,
        class_names,
        f"Hierarchical Transformer-GRU Ablation {variant} Test Confusion Matrix",
    )

    sample_size = None
    sample_seed = 42

    train_sample_indices = stratified_sample_indices(
        train_dataset.y, sample_size, sample_seed
    )
    train_sample_predictions = np.argmax(
        model.predict(
            _select_input_dataset(train_dataset, input_key, train_sample_indices),
            verbose=1,
        ),
        axis=-1,
    )
    if len(val_dataset.y):
        val_sample_indices = stratified_sample_indices(
            val_dataset.y, sample_size, sample_seed + 1
        )
        val_sample_predictions = np.argmax(
            model.predict(
                _select_input_dataset(val_dataset, input_key, val_sample_indices),
                verbose=1,
            ),
            axis=-1,
        )
    else:
        val_sample_indices = np.empty(0, dtype=np.int64)
        val_sample_predictions = np.empty(0, dtype=np.int64)

    train_cm_counts = calculate_confusion_matrix_counts(
        train_dataset.y[train_sample_indices],
        train_sample_predictions,
        len(class_names),
    )
    val_cm_counts = calculate_confusion_matrix_counts(
        val_dataset.y[val_sample_indices],
        val_sample_predictions,
        len(class_names),
    )
    save_confusion_matrix_figure(
        train_cm_counts,
        train_cm_path,
        class_names,
        f"Hierarchical Transformer-GRU Ablation {variant} Train Confusion Matrix",
    )
    save_confusion_matrix_figure(
        val_cm_counts,
        val_cm_path,
        class_names,
        f"Hierarchical Transformer-GRU Ablation {variant} Validation Confusion Matrix",
    )

    # ==========================================================
    # Metrics and classification report
    # ==========================================================

    print("\n======================")
    print(f"Evaluation Result (Variant {variant})")
    print("======================")
    test_metrics = calculate_classification_metrics(y_true, y_pred, class_names)
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        print(f"{key}: {test_metrics[key]:.4f}")
    print("\nClassification Report\n")
    print(test_metrics["classification_report_text"])

    param_counts = parameter_counts(model)
    best_training_metrics = load_best_training_metrics(best_training_metrics_path)

    full_report = build_evaluation_report(
        model_name=model_name,
        test_results=test_results,
        class_names=class_names,
        best_training_report=best_training_metrics,
        test_classification_report=test_metrics["classification_report"],
        extra={
            "base_model": "hierarchical_transformer_gru",
            "ablation_variant": variant,
            "input_key": input_key,
            "dataset": dataset_params,
            "split": split,
            "model": model_params,
            "training": training_params,
            "parameter_counts": param_counts,
            "inference_time_ms": mean_latency_ms,
            "mean_latency_ms": mean_latency_ms,
            "model_complexity": complexity_metrics,
        },
    )

    save_json_report(full_report, metrics_json_path)
    save_text_report(full_report, metrics_text_path)
    print(f"Classification report disimpan ke: {metrics_json_path}")
    print(f"Text report disimpan ke: {metrics_text_path}")

    # ==========================================================
    # Log to MLflow (resume the training run)
    # ==========================================================

    run_id = log_evaluation_to_mlflow(
        run_id=load_run_id(run_id_path),
        report=full_report,
        report_path=metrics_json_path,
        artifact_paths=[
            test_cm_path,
            train_cm_path,
            val_cm_path,
            metrics_text_path,
        ],
    )

    print(f"Metrik evaluasi di-log ke MLflow run: {run_id}")
    print(f"\nAblation ({variant}) evaluation successfully finished and logged.")


if __name__ == "__main__":
    main()
