"""Train ablation variants (A, B, C) of the Hierarchical Transformer-GRU model."""

import argparse
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import mlflow
from tensorflow import keras

from data.task import validate_experiment
from data.transformer_gru_dataset import TransformerGRUDataset
from model.hierarchical_transformer_gru_ablation import (
    VALID_VARIANTS,
    ablation_input_key,
    ablation_model_name,
    build_hierarchical_transformer_gru_ablation,
    normalize_variant,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an ablation variant (A, B, or C) of hierarchical_transformer_gru."
    )
    parser.add_argument(
        "--variant",
        required=True,
        choices=list(VALID_VARIANTS) + [v.lower() for v in VALID_VARIANTS],
        help="Ablation variant: A (spatial only), B (spatial + sequential), C (engineered features + sequential).",
    )
    return parser.parse_args()


def _select_input_dataset(dataset: TransformerGRUDataset, input_key: str):
    return dataset.to_tf_dataset().map(lambda x, y: (x[input_key], y))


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
    dataset = params["dataset"]
    task = validate_experiment(params, "hierarchical_transformer_gru")
    num_classes = task["num_classes"]
    split = params["split"]
    model_params = load_params("model.hierarchical_transformer_gru")
    training = load_params("training.hierarchical_transformer_gru")
    mlflow_params = load_params("mlflow")
    window_size = int(split.get("window_size", 20))

    best_path = f"checkpoints/{model_name}_best.keras"
    final_path = f"checkpoints/{model_name}_final.keras"
    run_id_path = f"checkpoints/{model_name}_mlflow_run_id.txt"
    best_metrics_path = f"reports/metrics/{model_name}_best_training_metrics.json"
    report_path = f"reports/model_summaries/{model_name}_model_report.txt"

    # ==========================================================
    # Dataset (TransformerGRUDataset, filtered to the variant's single input)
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
        label_rule=model_params.get("label_rule", "last_frame"),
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
        label_rule=model_params.get("label_rule", "last_frame"),
    )
    has_validation = len(val.y) > 0
    monitor = "val_f1_macro" if has_validation else "f1_macro"

    # ==========================================================
    # Model and build
    # ==========================================================

    strategy = setup_device_strategy()
    with strategy.scope():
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
        model_name,
        model,
        {
            "base_model": "hierarchical_transformer_gru",
            "ablation_variant": variant,
            "input_key": input_key,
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
    extra_params = {
        "base_model": "hierarchical_transformer_gru",
        "ablation_variant": variant,
        "input_key": input_key,
        **parameter_counts(model),
        **{f"model.{k}": v for k, v in model_params.items()},
        **{f"training.{k}": v for k, v in training.items()},
    }
    with mlflow.start_run(run_name=generate_run_name(model_name)) as run:
        save_run_id(run.info.run_id, run_id_path)
        log_standard_params(model_name, model, extra_params=extra_params)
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
            fit_kwargs["validation_data"] = _select_input_dataset(val, input_key)

        model.fit(_select_input_dataset(train, input_key), **fit_kwargs)
        model.save(final_path)

        log_artifact_organized(best_path)
        log_artifact_organized(final_path)
        log_artifact_organized(best_metrics_path)

    print(f"Hierarchical Transformer-GRU ablation ({variant}) training finished successfully.")


if __name__ == "__main__":
    main()
