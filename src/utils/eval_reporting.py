"""Shared evaluation, confusion-matrix, and report utilities."""

import json
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils.mlflow_utils import log_artifact_organized


def stratified_sample_indices(y, max_samples: int | None, seed: int) -> np.ndarray:
    """Select rows proportionally, or all rows when ``max_samples`` is None."""
    if max_samples is None:
        return np.arange(len(y))
    if len(y) <= max_samples:
        return np.arange(len(y))

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target_counts = counts * max_samples / len(y)
    sample_counts = np.floor(target_counts).astype(int)
    remainder = max_samples - int(sample_counts.sum())
    order = np.argsort(-(target_counts - sample_counts))
    sample_counts[order[:remainder]] += 1

    selected = []
    for cls, count in zip(classes, sample_counts):
        class_indices = np.flatnonzero(y == cls)
        selected.append(rng.choice(class_indices, size=count, replace=False))

    selected = np.concatenate(selected)
    rng.shuffle(selected)
    return selected


def calculate_confusion_matrix_counts(y_true, y_pred, num_classes: int) -> np.ndarray:
    """Return counts for every class, including classes absent from the split."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0 or y_pred.size == 0:
        return np.zeros((num_classes, num_classes), dtype=int)
    return confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))


def save_confusion_matrix_figure(
    counts: np.ndarray,
    path: Path,
    class_names: list[str],
    title: str,
):
    """Save row percentages and raw counts together in each cell."""
    percentages = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1) * 100
    figsize = (14, 10) if len(class_names) > 7 else (11, 8)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        percentages,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        vmin=0,
        vmax=100,
        ax=ax,
    )
    for row, col in np.ndindex(counts.shape):
        count = counts[row, col]
        percentage = percentages[row, col]
        color = "white" if percentage > 55 else "#262626"
        if count == 0:
            color = "#777777"
        ax.text(
            col + 0.5, row + 0.36, f"{percentage:.2f}%",
            ha="center", va="center", fontsize=10, color=color,
        )
        ax.text(
            col + 0.5, row + 0.67, f"({count:,})",
            ha="center", va="center", fontsize=9, color=color,
        )
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def calculate_classification_metrics(y_true, y_pred, class_names: list[str]):
    """Calculate scalar and per-class classification metrics."""
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            digits=4,
            zero_division=0,
            output_dict=True,
        ),
        "classification_report_text": report_text,
    }


def load_best_training_metrics(path: str | Path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def build_metric_comparison(best_training_report, test_metrics):
    if best_training_report is None:
        return None

    best_metrics = best_training_report.get("best_metrics", {})
    metric_names = ("loss", "accuracy", "precision_macro", "recall_macro", "f1_macro")
    return {
        "best_epoch": best_training_report.get("best_epoch"),
        "best_train": {key: best_metrics.get(key) for key in metric_names},
        "best_validation": {
            key: best_metrics.get(f"val_{key}") for key in metric_names
        },
        "test": test_metrics,
    }


def build_evaluation_report(
    *,
    model_name: str,
    test_results: dict,
    class_names: list[str],
    best_training_report=None,
    test_classification_report=None,
    extra: dict | None = None,
):
    """Build the common JSON report structure used by both evaluators."""
    test_metrics = {
        "loss": float(test_results["loss"]),
        "accuracy": float(test_results["accuracy"]),
        "precision_macro": float(test_results["precision_macro"]),
        "recall_macro": float(test_results["recall_macro"]),
        "f1_macro": float(test_results["f1_macro"]),
    }
    report = {
        "model": model_name,
        "test": {
            "loss": test_metrics["loss"],
            "accuracy": test_metrics["accuracy"],
            "precision_macro": test_metrics["precision_macro"],
            "recall_macro": test_metrics["recall_macro"],
            "f1_macro": test_metrics["f1_macro"],
            "classification_report": test_classification_report,
        },
        "class_names": class_names,
    }
    if best_training_report is not None:
        report["comparison"] = build_metric_comparison(
            best_training_report, test_metrics
        )
    if extra:
        report.update(extra)
    return report


def save_json_report(report: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))


def save_text_report(report: dict, path: str | Path):
    """Save a compact, human-readable version of the evaluation report."""
    test = report["test"]
    lines = [
        f"Model: {report['model']}",
        "",
        "TEST METRICS",
        "------------",
    ]
    for key in ("loss", "accuracy", "precision_macro", "recall_macro", "f1_macro"):
        lines.append(f"{key:20}: {test[key]:.6f}")

    efficiency_lines = []
    latency_ms = report.get("inference_time_ms") or report.get("mean_latency_ms")
    if latency_ms is not None:
        efficiency_lines.append(f"{'Inference time (ms)':24}: {float(latency_ms):.4f}")
    complexity = report.get("model_complexity") or {}
    if complexity.get("model_size_mb") is not None:
        efficiency_lines.append(f"{'Model size (MB)':24}: {float(complexity['model_size_mb']):.4f}")
    if complexity.get("weights_size_mb") is not None:
        efficiency_lines.append(f"{'Weights size (MB)':24}: {float(complexity['weights_size_mb']):.4f}")
    if complexity.get("flops") is not None:
        efficiency_lines.append(f"{'FLOPs':24}: {int(complexity['flops']):,}")
    if efficiency_lines:
        lines.extend(["", "MODEL COMPLEXITY & EFFICIENCY", "-----------------------------", *efficiency_lines])

    comparison = report.get("comparison")
    if comparison:
        lines.extend(["", "CHECKPOINT VS TEST", "-------------------"])
        rows = [
            ("best_train", comparison.get("best_train", {})),
            ("best_validation", comparison.get("best_validation", {})),
            ("test", comparison.get("test", {})),
        ]
        lines.append(f"Best checkpoint epoch: {comparison.get('best_epoch')}")
        lines.append("")
        lines.append(
            "split                      loss       accuracy   precision   recall      f1"
        )
        def _fmt(v):
            return f"{float(v):.6f}" if v is not None else "N/A       "

        for name, values in rows:
            values = values or {}
            lines.append(
                f"{name:28} "
                f"{_fmt(values.get('loss'))}   "
                f"{_fmt(values.get('accuracy'))}   "
                f"{_fmt(values.get('precision_macro'))}   "
                f"{_fmt(values.get('recall_macro'))}   "
                f"{_fmt(values.get('f1_macro'))}"
            )

    classification_report = test.get("classification_report")
    if classification_report:
        lines.extend(["", "CLASSIFICATION REPORT", "----------------------"])
        lines.append(
            "class                 precision   recall      f1          support"
        )
        for class_name, values in classification_report.items():
            if not isinstance(values, dict) or "precision" not in values:
                continue
            lines.append(
                f"{class_name:22} "
                f"{values['precision']:.6f}   "
                f"{values['recall']:.6f}   "
                f"{values['f1-score']:.6f}   "
                f"{int(values['support']):>8,}"
            )

    for split in ("train", "val", "test"):
        matrix_key = f"{split}_confusion_matrix"
        counts_key = f"{split}_confusion_matrix_counts"
        if matrix_key not in report:
            continue
        lines.extend(["", f"{split.upper()} CONFUSION MATRIX (%)", "-" * 28])
        lines.append("true \\ predicted")
        lines.extend(_format_matrix(report["class_names"], report[matrix_key]))
        if counts_key in report:
            lines.extend(["", f"{split.upper()} CONFUSION MATRIX (COUNTS)", "-" * 35])
            lines.append("true \\ predicted")
            lines.extend(_format_matrix(report["class_names"], report[counts_key]))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _format_matrix(class_names, matrix):
    header = "true \\ predicted | " + " | ".join(f"{name:>10}" for name in class_names)
    separator = "-" * len(header)
    rows = [header, separator]
    for name, values in zip(class_names, matrix):
        rows.append(
            f"{name:17} | "
            + " | ".join(
                f"{float(value):10.2f}"
                if isinstance(value, float)
                else f"{int(value):10d}"
                for value in values
            )
        )
    return rows


def log_evaluation_to_mlflow(
    *,
    run_id: str | None,
    report: dict,
    report_path: str | Path,
    artifact_paths: list[str | Path],
):
    """Log standardized test metrics and report artifacts to the active run."""
    with mlflow.start_run(run_id=run_id) as run:
        if run_id is None:
            print("WARNING: MLflow run ID tidak ditemukan -- memakai run baru.")

        test_report = report.get("test") if isinstance(report.get("test"), dict) else report
        for metric_key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "loss"):
            metric_val = test_report.get(metric_key)
            if metric_val is not None:
                mlflow.log_metric(f"test_{metric_key}", float(metric_val))

        latency_ms = report.get("inference_time_ms") or report.get("mean_latency_ms")
        if latency_ms is not None:
            mlflow.log_metric("inference_latency_ms", float(latency_ms))

        complexity = report.get("model_complexity") or {}
        if complexity.get("model_size_mb") is not None:
            mlflow.log_metric("model_size_mb", float(complexity["model_size_mb"]))
        if complexity.get("weights_size_mb") is not None:
            mlflow.log_metric("weights_size_mb", float(complexity["weights_size_mb"]))
        if complexity.get("flops") is not None:
            mlflow.log_metric("flops", float(complexity["flops"]))

        log_artifact_organized(report_path, "reports")
        for artifact_path in artifact_paths:
            log_artifact_organized(artifact_path)

    return run.info.run_id


def _count_einsum_flops(op) -> int | None:
    """Compute exact 2*MACs FLOPs for a TF Einsum op when all dimensions are static."""
    eq = op.get_attr("equation").decode("utf-8")
    if "->" not in eq or "..." in eq:
        return None
    lhs, rhs = eq.split("->", 1)
    in_subs = [s.strip() for s in lhs.split(",")]
    if len(in_subs) != len(op.inputs):
        return None
    dims: dict[str, int] = {}
    for sub, inp in zip(in_subs, op.inputs):
        shape = inp.get_shape().as_list()
        if len(sub) != len(shape):
            return None
        for ch, dim in zip(sub, shape):
            if dim is None:
                return None
            if ch in dims and dims[ch] != dim:
                return None
            dims[ch] = int(dim)
    total_idx = set("".join(in_subs)) | set(rhs.strip())
    if not total_idx:
        return 0
    prod = 1
    for ch in total_idx:
        prod *= dims[ch]
    return 2 * prod


def _count_unprofiled_ops_flops(graph) -> dict:
    """Count FLOPs for ops skipped by TF1's ProfileOptionBuilder.float_operation().

    TF1's built-in FLOP registry omits ``Einsum`` (used by Keras
    ``MultiHeadAttention``) as well as common elementwise activations
    (``Tanh``, ``Sigmoid``, ``Relu``, ``Rsqrt``, ``Exp``).
    """
    activation_cost = {
        "Relu": 1,
        "Exp": 1,
        "Rsqrt": 1,
        "Sigmoid": 4,
        "Tanh": 4,
    }
    einsum_flops = 0
    activation_flops = 0
    uncounted_einsum_ops: list[str] = []

    for op in graph.get_operations():
        if op.type == "Einsum":
            op_flops = _count_einsum_flops(op)
            if op_flops is None:
                uncounted_einsum_ops.append(op.name)
            else:
                einsum_flops += op_flops
        elif op.type in activation_cost:
            shape = op.outputs[0].get_shape().as_list()
            if all(d is not None for d in shape):
                n_el = 1
                for d in shape:
                    n_el *= int(d)
                activation_flops += n_el * activation_cost[op.type]

    return {
        "einsum": einsum_flops,
        "activations": activation_flops,
        "uncounted_einsum_ops": uncounted_einsum_ops,
    }


def compute_model_complexity(model, model_path: str | Path | None = None) -> dict:
    """Compute Model size (MB), Weights size (MB), and FLOPs."""
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2_as_graph,
    )
    from tensorflow.python.profiler.model_analyzer import profile
    from tensorflow.python.profiler.option_builder import ProfileOptionBuilder

    weights_bytes = sum(int(w.numpy().nbytes) for w in model.weights)
    weights_size_mb = float(weights_bytes / (1024 * 1024))

    if model_path is not None and Path(model_path).exists():
        model_size_mb = float(Path(model_path).stat().st_size / (1024 * 1024))
    else:
        model_size_mb = weights_size_mb

    flops_count = None
    flops_breakdown = None

    try:
        if isinstance(model.input, dict):
            input_specs = {
                k: tf.TensorSpec([1, *v.shape[1:]], v.dtype)
                for k, v in model.input.items()
            }

            @tf.function
            def forward_fn(inputs_dict):
                return model(inputs_dict, training=False)

            concrete_func = forward_fn.get_concrete_function(input_specs)
        else:
            inputs_list = model.inputs if isinstance(model.inputs, (list, tuple)) else [model.inputs]
            input_specs = [
                tf.TensorSpec([1, *inp.shape[1:]], inp.dtype)
                for inp in inputs_list
            ]

            @tf.function
            def forward_fn(*args):
                return model(list(args) if len(args) > 1 else args[0], training=False)

            concrete_func = forward_fn.get_concrete_function(*input_specs)

        _, graph_def = convert_variables_to_constants_v2_as_graph(concrete_func)
        with tf.Graph().as_default() as graph:
            tf.graph_util.import_graph_def(graph_def, name="")
            opts = ProfileOptionBuilder.float_operation()
            opts["output"] = "none"
            prof = profile(
                graph=graph,
                run_meta=tf.compat.v1.RunMetadata(),
                cmd="op",
                options=opts,
            )
            tf_flops = int(prof.total_float_ops)
            extra = _count_unprofiled_ops_flops(graph)
            flops_count = tf_flops + extra["einsum"] + extra["activations"]
            flops_breakdown = {
                "tf_profiler": tf_flops,
                "einsum": extra["einsum"],
                "activations": extra["activations"],
                "uncounted_einsum_ops": extra["uncounted_einsum_ops"],
            }
    except Exception as e:
        print(f"Notice: Could not compute FLOPs: {e}")

    return {
        "model_size_mb": model_size_mb,
        "weights_size_mb": weights_size_mb,
        "flops": flops_count,
        "flops_breakdown": flops_breakdown,
    }


def benchmark_inference_time_ms(
    model,
    sample_inputs,
    warmup: int = 10,
    runs: int = 100,
) -> float:
    """Measure single-sample inference latency (ms) using compiled tf.function."""
    from time import perf_counter
    import tensorflow as tf

    @tf.function
    def _infer(x):
        return model(x, training=False)

    # Warm-up runs (also triggers graph tracing)
    for _ in range(warmup):
        out = _infer(sample_inputs)
        _ = out.numpy()

    durations = []
    for _ in range(runs):
        t0 = perf_counter()
        out = _infer(sample_inputs)
        _ = out.numpy()
        durations.append((perf_counter() - t0) * 1000.0)

    return float(np.mean(durations))
