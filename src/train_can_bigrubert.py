"""Train the TensorFlow CAN-BiGRUBERT reproduction."""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import json

import mlflow
from tensorflow import keras

from data.can_bigrubert_dataset import CANBiGRUBERTDataset
from model.can_bigrubert import build_can_bigrubert, parameter_counts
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
task = validate_experiment(params, "can_bigrubert")
num_classes = task["num_classes"]
split = params["split"]
model_params = params["model"]["can_bigrubert"]
training = params["training"]["can_bigrubert"]
mlflow_params = params["mlflow"]
window_size = int(split["window_size"])
best_path = "checkpoints/can_bigrubert_best.keras"
final_path = "checkpoints/can_bigrubert_final.keras"
run_id_path = "checkpoints/can_bigrubert_mlflow_run_id.txt"
best_metrics_path = "reports/metrics/can_bigrubert_best_training_metrics.json"
report_path = "reports/model_summaries/can_bigrubert_model_report.txt"


# ==========================================================
# Dataset
# ==========================================================

train = CANBiGRUBERTDataset(
    f"{dataset['processed_dir']}/train.parquet",
    model_params["tokenizer_checkpoint"],
    window_size,
    model_params["max_length"],
    training["batch_size"],
    True,
    split["random_seed"],
    source_path=dataset["prepared_path"],
)
val = CANBiGRUBERTDataset(
    f"{dataset['processed_dir']}/val.parquet",
    model_params["tokenizer_checkpoint"],
    window_size,
    model_params["max_length"],
    training["batch_size"],
    False,
    split["random_seed"],
    source_path=dataset["prepared_path"],
)
has_validation = len(val.y) > 0
monitor = "val_f1_macro" if has_validation else "f1_macro"


# ==========================================================
# Model and build
# ==========================================================

strategy = setup_device_strategy()
with strategy.scope():
    model = build_can_bigrubert(
        window_size,
        model_params["max_length"],
        model_params["bert_checkpoint"],
        model_params["bigru_hidden_size"],
        model_params["dropout"],
        num_classes,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
        ),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            MacroPrecision(num_classes),
            MacroRecall(num_classes),
            MacroF1Score(num_classes),
        ],
    )
model.summary()
counts = parameter_counts(model)
print(json.dumps(counts, indent=2))
write_model_report(
    report_path,
    "can_bigrubert",
    model,
    {
        "dataset": dataset,
        "task": task,
        "split": split,
        "model": model_params,
        "training": training,
        "window_size": window_size,
        "num_classes": num_classes,
    },
    parameter_counts=counts,
)


# ==========================================================
# MLflow tracking
# ==========================================================

mlflow.set_tracking_uri(get_tracking_uri(mlflow_params))
mlflow.set_experiment(get_experiment_name(mlflow_params))
with mlflow.start_run(run_name=generate_run_name("can_bigrubert")) as run:
    save_run_id(run.info.run_id, run_id_path)
    mlflow.log_params({f"split.{key}": value for key, value in split.items()})
    mlflow.log_params({f"model.{key}": value for key, value in model_params.items()})
    mlflow.log_params({f"training.{key}": value for key, value in training.items()})
    mlflow.log_param("window_size", window_size)
    mlflow.log_param("stride", split["stride"])
    log_artifact_organized(report_path, "reports/model_summaries")
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            best_path,
            monitor=monitor,
            mode="max",
            save_best_only=True,
        ),
        # keras.callbacks.EarlyStopping(
        #     monitor=monitor,
        #     mode="min",
        #     patience=training["early_stopping_patience"],
        #     min_delta=training["early_stopping_min_delta"],
        #     restore_best_weights=True,
        # ),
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
print("CAN-BiGRUBERT training finished.")
