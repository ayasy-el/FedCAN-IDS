#!/usr/bin/env python3
"""Download model checkpoints (and optionally MLflow run IDs) from DagsHub for a given experiment."""

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import mlflow
from mlflow.tracking import MlflowClient

from utils.mlflow_utils import init_dagshub

RUN_NAME_TO_PREFIX = {
    # road
    "mlp_window": "mlp_window",
    "can_ae": "can_ae_transformer",
    "tct ids": "tct_ids",
    "cnn_lstm": "cnn_lstm",
    "transformer_gru": "hierarchical_transformer_gru",
    # canmirgu
    "mlp window": "mlp_window",
    "can ae": "can_ae_transformer",
    "cnn-lstm": "cnn_lstm",
    "hier_trans": "hierarchical_transformer_gru",
    # a&d
    "auto_encoder": "can_ae_transformer",
    "tcn": "tct_ids",
    "hier_transformer-gru": "hierarchical_transformer_gru",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch checkpoints from DagsHub MLflow")
    parser.add_argument("--experiment", required=True, help="MLflow experiment name (e.g. road, canmirgu, a&d)")
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoints")
    parser.add_argument(
        "--no-run-id",
        action="store_true",
        help="Do not write *_mlflow_run_id.txt files (eval will log to a new MLflow run)",
    )
    parser.add_argument(
        "--tracking-uri",
        default="https://dagshub.com/ayasy-el/FedCAN-IDS.mlflow",
        help="MLflow tracking URI",
    )
    args = parser.parse_args()

    init_dagshub()
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        raise ValueError(f"Experiment '{args.experiment}' not found")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    for _, row in runs.iterrows():
        run_id = row["run_id"]
        run_name = row.get("tags.mlflow.runName")
        prefix = RUN_NAME_TO_PREFIX.get(run_name)
        if not prefix:
            print(f"[SKIP] Unknown runName: {run_name} ({run_id})")
            continue

        if not args.no_run_id:
            run_id_file = out_dir / f"{prefix}_mlflow_run_id.txt"
            run_id_file.write_text(run_id)
            print(f"[RUN_ID] {run_name} -> {run_id_file}")

        for subdir in ["models", "preprocessing", "checkpoints", ""]:
            arts = client.list_artifacts(run_id, subdir) if subdir else client.list_artifacts(run_id)
            for a in arts:
                if a.is_dir:
                    continue
                fname = os.path.basename(a.path)
                if fname.endswith(".keras") or fname.endswith(".json") or fname.endswith(".h5"):
                    local_tmp = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=a.path)
                    dst = out_dir / fname
                    shutil.copy2(local_tmp, dst)
                    print(f"  [DOWNLOAD] {a.path} -> {dst}")


if __name__ == "__main__":
    main()
