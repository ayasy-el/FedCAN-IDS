"""Evaluation script for Federated Learning models on test data."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from tensorflow import keras

from data.task import validate_experiment
from fl.models import get_model_and_dataset
from utils.eval_reporting import (
    benchmark_inference_time_ms,
    build_evaluation_report,
    calculate_classification_metrics,
    calculate_confusion_matrices,
    compute_model_complexity,
    load_best_training_metrics,
    log_evaluation_to_mlflow,
    save_confusion_matrix_figure,
    save_json_report,
    save_text_report,
    stratified_sample_indices,
)
from utils.mlflow_utils import init_mlflow, load_run_id, write_model_report, get_experiment_name, get_tracking_uri
from utils.params import load_params


def evaluate_federated_model(model_name: str = "hierarchical_transformer_gru", params: dict | None = None) -> None:
    if params is None:
        params = load_params()

    init_mlflow()

    dataset_params = params["dataset"]
    task = validate_experiment(params, model_name)
    num_classes = task["num_classes"]
    class_names = task["class_names"]
    split = params.get("split", {})
    model_params = params.get("model", {}).get(model_name, {})
    fl_params = params.get("federated", {})
    mlflow_params = params.get("mlflow", {})

    processed_dir = Path(dataset_params["processed_dir"])
    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"

    model_path = Path("checkpoints") / f"fl_{model_name}_best.keras"
    run_id_path = Path("checkpoints") / f"fl_{model_name}_mlflow_run_id.txt"
    best_metrics_path = Path("reports/metrics") / f"fl_{model_name}_best_metrics.json"

    reports_metrics_dir = Path("reports/metrics")
    reports_figures_dir = Path("reports/figures")
    reports_metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_json_path = reports_metrics_dir / f"fl_{model_name}_classification_report.json"
    metrics_text_path = reports_metrics_dir / f"fl_{model_name}_classification_report.txt"
    train_cm_path = reports_figures_dir / f"fl_{model_name}_train_confusion_matrix.png"
    val_cm_path = reports_figures_dir / f"fl_{model_name}_val_confusion_matrix.png"
    test_cm_path = reports_figures_dir / f"fl_{model_name}_test_confusion_matrix.png"
    test_cm_counts_path = reports_figures_dir / f"fl_{model_name}_test_confusion_matrix_counts.png"

    tracking_uri = get_tracking_uri(mlflow_params)
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = get_experiment_name(mlflow_params)
    mlflow.set_experiment(experiment_name)

    # 1. Load Datasets
    print(f"\n[Eval] Loading datasets for {model_name}...")
    _, test_dataset = get_model_and_dataset(
        model_name=model_name,
        data_path=test_path,
        params=params,
        is_training=False,
    )
    _, val_dataset = get_model_and_dataset(
        model_name=model_name,
        data_path=val_path,
        params=params,
        is_training=False,
    )
    _, train_dataset = get_model_and_dataset(
        model_name=model_name,
        data_path=train_path,
        params=params,
        is_training=False,
    )

    # 2. Load Model
    if not model_path.exists():
        raise FileNotFoundError(f"Federated best model checkpoint not found: {model_path}")

    # Build blank architecture and load weights
    model, _ = get_model_and_dataset(
        model_name=model_name,
        data_path=test_path,
        params=params,
        is_training=False,
    )
    try:
        model.load_weights(str(model_path))
    except Exception:
        # Fallback to keras.models.load_model
        model = keras.models.load_model(str(model_path), compile=False)

    print(f"[Eval] Model loaded successfully from {model_path}")

    # 3. Latency & Complexity Benchmark
    if len(test_dataset.y) > 0:
        w = test_dataset._window_at(0)
        if isinstance(w, tuple) and len(w) == 2:
            sample_input = [np.expand_dims(x, 0) for x in w]
        elif isinstance(w, tuple) and len(w) == 4:
            sample_input = [np.expand_dims(w[0], 0), np.expand_dims(w[1], 0)]
        else:
            sample_input = np.expand_dims(w, 0)

        mean_latency_ms = benchmark_inference_time_ms(model, sample_input, warmup=10, runs=100)
        print(f"[Eval] Single-sample inference time: {mean_latency_ms:.4f} ms")
    else:
        mean_latency_ms = None

    complexity_metrics = compute_model_complexity(model, model_path=model_path)
    print(
        f"[Eval] Model size: {complexity_metrics['model_size_mb']:.4f} MB | "
        f"Weights size: {complexity_metrics['weights_size_mb']:.4f} MB"
    )
    if complexity_metrics["flops"] is not None:
        print(f"[Eval] FLOPs: {complexity_metrics['flops']:,}")

    # 4. Evaluate on Test Set
    test_tf = test_dataset.to_tf_dataset()
    test_results = model.evaluate(test_tf, verbose=1, return_dict=True)

    print("\n[Eval] Global Model Test Results:")
    for k, v in test_results.items():
        print(f"  {k}: {v:.4f}")

    predictions = model.predict(test_tf, verbose=1)
    y_true = test_dataset.y
    y_pred = np.argmax(np.asarray(predictions), axis=-1)

    # 5. Confusion Matrices
    test_cm_counts, test_cm = calculate_confusion_matrices(y_true, y_pred, len(class_names))
    save_confusion_matrix_figure(
        test_cm,
        test_cm_path,
        class_names,
        f"FL {model_name} Test Confusion Matrix",
        percentage=True,
    )
    save_confusion_matrix_figure(
        test_cm_counts,
        test_cm_counts_path,
        class_names,
        f"FL {model_name} Test Confusion Matrix (Counts)",
        percentage=False,
    )

    # Train / Val sample confusion matrices
    sample_size = 5000
    train_sample_idx = stratified_sample_indices(train_dataset.y, sample_size, 42)
    train_preds = np.argmax(model.predict(train_dataset.to_tf_dataset(train_sample_idx), verbose=0), axis=-1)
    _, train_cm = calculate_confusion_matrices(train_dataset.y[train_sample_idx], train_preds, len(class_names))
    save_confusion_matrix_figure(
        train_cm, train_cm_path, class_names, f"FL {model_name} Train Confusion Matrix", percentage=True
    )

    if len(val_dataset.y) > 0:
        val_sample_idx = stratified_sample_indices(val_dataset.y, sample_size, 43)
        val_preds = np.argmax(model.predict(val_dataset.to_tf_dataset(val_sample_idx), verbose=0), axis=-1)
        _, val_cm = calculate_confusion_matrices(val_dataset.y[val_sample_idx], val_preds, len(class_names))
        save_confusion_matrix_figure(
            val_cm, val_cm_path, class_names, f"FL {model_name} Val Confusion Matrix", percentage=True
        )

    # 6. Classification Metrics Report
    test_metrics = calculate_classification_metrics(y_true, y_pred, class_names)
    test_results.setdefault("precision_macro", test_metrics["precision_macro"])
    test_results.setdefault("recall_macro", test_metrics["recall_macro"])
    test_results.setdefault("f1_macro", test_metrics["f1_macro"])

    print(f"\nAccuracy: {test_metrics['accuracy']:.4f}")
    print(f"Precision Macro: {test_metrics['precision_macro']:.4f}")
    print(f"Recall Macro: {test_metrics['recall_macro']:.4f}")
    print(f"F1 Macro: {test_metrics['f1_macro']:.4f}\n")
    print(test_metrics["classification_report_text"])

    best_tr_metrics = load_best_training_metrics(best_metrics_path) if best_metrics_path.exists() else None
    param_counts = {
        "total_parameters": int(model.count_params()),
        "trainable_parameters": int(sum(int(w.numpy().size) for w in model.trainable_weights)),
    }

    full_report = build_evaluation_report(
        model_name=f"fl_{model_name}",
        test_results=test_results,
        class_names=class_names,
        best_training_report=best_tr_metrics,
        test_classification_report=test_metrics["classification_report"],
        extra={
            "dataset": dataset_params,
            "split": split,
            "model": model_params,
            "federated": fl_params,
            "parameter_counts": param_counts,
            "inference_time_ms": mean_latency_ms,
            "mean_latency_ms": mean_latency_ms,
            "model_complexity": complexity_metrics,
        },
    )

    save_json_report(full_report, metrics_json_path)
    save_text_report(full_report, metrics_text_path)

    model_report_path = Path("reports/model_summaries") / f"fl_{model_name}_model_report.txt"
    if not model_report_path.exists():
        model_report_path.parent.mkdir(parents=True, exist_ok=True)
        write_model_report(
            path=model_report_path,
            model_name=f"fl_{model_name}",
            model=model,
            sections={
                "dataset": dataset_params,
                "split": split,
                "federated": fl_params,
                "model": model_params,
                "training": params.get("training", {}).get(model_name, {}),
            },
        )

    # 7. Log to MLflow / DagsHub
    run_id = load_run_id(run_id_path) if run_id_path.exists() else None

    # Collect all evaluation, pre-training, and training artifacts to upload
    all_artifacts = [
        test_cm_counts_path,
        test_cm_path,
        train_cm_path,
        val_cm_path,
        metrics_text_path,
    ]
    federated_summary = processed_dir / "federated" / "partition_summary.json"
    fl_round_metrics = reports_metrics_dir / f"fl_{model_name}_metrics.json"
    fl_final_model = Path("checkpoints") / f"fl_{model_name}_final.keras"

    for extra_path in (
        model_report_path,
        federated_summary,
        best_metrics_path,
        fl_round_metrics,
        model_path,
        fl_final_model,
    ):
        if extra_path.exists():
            all_artifacts.append(extra_path)

    active_run_id = log_evaluation_to_mlflow(
        run_id=run_id,
        report=full_report,
        report_path=metrics_json_path,
        artifact_paths=all_artifacts,
    )
    with mlflow.start_run(run_id=active_run_id):
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            if k in test_metrics:
                mlflow.log_metric(f"test_{k}", float(test_metrics[k]))
        if mean_latency_ms is not None:
            mlflow.log_metric("inference_time_ms", float(mean_latency_ms))
            mlflow.log_metric("inference_latency_ms", float(mean_latency_ms))
        if complexity_metrics.get("model_size_mb") is not None:
            mlflow.log_metric("model_size_mb", float(complexity_metrics["model_size_mb"]))
        if complexity_metrics.get("weights_size_mb") is not None:
            mlflow.log_metric("weights_size_mb", float(complexity_metrics["weights_size_mb"]))
        if complexity_metrics.get("flops") is not None:
            mlflow.log_metric("flops", float(complexity_metrics["flops"]))
    print(f"[Eval] Attached evaluation results and artifacts to MLflow run {active_run_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Federated Learning Model")
    parser.add_argument(
        "--model",
        type=str,
        default="hierarchical_transformer_gru",
        help="Model architecture: 'hierarchical_transformer_gru', 'cnn_lstm', 'transformer_gru'",
    )
    args = parser.parse_args()

    evaluate_federated_model(model_name=args.model)
