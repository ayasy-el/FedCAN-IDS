"""Train the Hierarchical Dual 1-Query Cross-Attention Transformer model."""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import mlflow
from tensorflow import keras

from data.task import validate_experiment
from data.transformer_gru_dataset import TransformerGRUDataset
from model.hierarchical_dual_cross_attn_transformer import (
    build_hierarchical_dual_cross_attn_transformer,
    parameter_counts,
)
from utils.metrics import MacroF1Score, MacroPrecision, MacroRecall
from utils.mlflow_utils import (
    BestEpochMetrics,
    MlflowEpochLogger,
    generate_run_name,
    get_experiment_name,
    get_tracking_uri,
    init_mlflow,
    log_artifact_organized,
    log_standard_params,
    save_run_id,
    setup_device_strategy,
    write_model_report,
)
from utils.params import load_params

init_mlflow()


# ==========================================================
# Load params.yaml
# ==========================================================

MODEL_NAME = "hierarchical_dual_cross_attn_transformer"

params = load_params()
dataset = params["dataset"]
task = validate_experiment(params, MODEL_NAME)
num_classes = task["num_classes"]
split = params["split"]
model_params = load_params(f"model.{MODEL_NAME}")
training = load_params(f"training.{MODEL_NAME}")
mlflow_params = load_params("mlflow")
window_size = int(split.get("window_size", 20))

best_path = f"checkpoints/{MODEL_NAME}_best.keras"
final_path = f"checkpoints/{MODEL_NAME}_final.keras"
run_id_path = f"checkpoints/{MODEL_NAME}_mlflow_run_id.txt"
best_metrics_path = f"reports/metrics/{MODEL_NAME}_best_training_metrics.json"
report_path = f"reports/model_summaries/{MODEL_NAME}_model_report.txt"


# ==========================================================
# Dataset (TransformerGRUDataset: 19 nibbles [B, W, 19] + features [B, W, 5])
# ==========================================================

train = TransformerGRUDataset(
    f"{dataset['processed_dir']}/train.parquet",
    window_size=window_size,
    rolling_w=model_params.get("rolling_w", 50),
    num_features=model_params.get("num_features", 5),
    batch_size=training["batch_size"],
    shuffle=True,
    random_seed=split.get("random_seed", 42),
    source_path=dataset["prepared_path"],
    label_rule=model_params.get("label_rule", "any_attack"),
)
val = TransformerGRUDataset(
    f"{dataset['processed_dir']}/val.parquet",
    window_size=window_size,
    rolling_w=model_params.get("rolling_w", 50),
    num_features=model_params.get("num_features", 5),
    batch_size=training["batch_size"],
    shuffle=False,
    random_seed=split.get("random_seed", 42),
    source_path=dataset["prepared_path"],
    label_rule=model_params.get("label_rule", "any_attack"),
)
has_validation = len(val.y) > 0
monitor = "val_f1_macro" if has_validation else "f1_macro"


# ==========================================================
# Model and build
# ==========================================================

strategy = setup_device_strategy()
with strategy.scope():
    model = build_hierarchical_dual_cross_attn_transformer(
        window_size=window_size,
        num_features=model_params.get("num_features", 5),
        num_classes=num_classes,
        d_model=model_params.get("d_model", 16),
        num_heads=model_params.get("num_heads", 2),
        dim_feedforward=model_params.get("dim_feedforward", 32),
        dropout=model_params.get("dropout", 0.1),
    )

    optimizer = keras.optimizers.Adam(
        learning_rate=float(training["learning_rate"])
    )

    model.compile(
        optimizer=optimizer,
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
    MODEL_NAME,
    model,
    {
        "dataset": dataset,
        "task": task,
        "split": split,
        "model": model_params,
        "training": training,
        "parameter_counts": parameter_counts(model),
        "num_classes": num_classes,
    },
)


# ==========================================================
# MLflow tracking
# ==========================================================

mlflow.set_tracking_uri(get_tracking_uri(mlflow_params))
mlflow.set_experiment(get_experiment_name(mlflow_params))
with mlflow.start_run(run_name=generate_run_name(MODEL_NAME)) as run:
    save_run_id(run.info.run_id, run_id_path)
    log_standard_params(MODEL_NAME, model, extra_params=parameter_counts(model))
    log_artifact_organized(report_path, "reports/model_summaries")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            best_path,
            monitor=monitor,
            mode="max",
            save_best_only=True,
        ),
        BestEpochMetrics(best_metrics_path, monitor=monitor, mode="max"),
        MlflowEpochLogger(),
    ]

    fit_kwargs = {"epochs": training["epochs"], "callbacks": callbacks}
    if has_validation:
        fit_kwargs["validation_data"] = val.to_tf_dataset()

    model.fit(train.to_tf_dataset(), **fit_kwargs)
    model.save(final_path)

    log_artifact_organized(best_path)
    log_artifact_organized(final_path)
    log_artifact_organized(best_metrics_path)

print("Hierarchical Dual Cross-Attention Transformer training finished successfully.")
