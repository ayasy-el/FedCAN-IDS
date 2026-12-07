"""Migrate all experiments, runs, full metric histories, params, tags, and artifacts
from DagsHub MLflow to a target MLflow Tracking Server (e.g., ssh ai MLflow).
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import dagshub
import mlflow
from mlflow.entities import Metric, Param, RunTag, ViewType
from mlflow.tracking import MlflowClient


def get_all_runs(client: MlflowClient, experiment_id: str, view_type: int) -> list:
    """Paginate through all runs in an experiment."""
    runs = []
    page_token = None
    while True:
        page = client.search_runs(
            experiment_ids=[experiment_id],
            run_view_type=view_type,
            max_results=1000,
            page_token=page_token,
        )
        runs.extend(page)
        page_token = page.token
        if not page_token:
            break
    return runs


def get_or_create_experiment(
    dst_client: MlflowClient, name: str, tags: dict[str, str]
) -> str:
    """Get existing experiment ID by name on destination, or create it."""
    existing = dst_client.get_experiment_by_name(name)
    if existing is not None:
        if existing.lifecycle_stage == "deleted":
            dst_client.restore_experiment(existing.experiment_id)
        return existing.experiment_id

    clean_tags = {
        k: v for k, v in tags.items() if not k.startswith("mlflow.")
    }
    return dst_client.create_experiment(name=name, tags=clean_tags or None)


def find_migrated_run(
    dst_client: MlflowClient, dst_exp_id: str, src_run_id: str
):
    """Check if src_run_id was already migrated to dst_exp_id."""
    runs = dst_client.search_runs(
        experiment_ids=[dst_exp_id],
        filter_string=f"tags.migrated_from_run_id = '{src_run_id}'",
        run_view_type=ViewType.ACTIVE_ONLY,
        max_results=10,
    )
    return runs[0] if runs else None


def log_batch_chunked(
    dst_client: MlflowClient,
    run_id: str,
    metrics: list[Metric] | None = None,
    params: list[Param] | None = None,
    tags: list[RunTag] | None = None,
) -> None:
    """Log metrics, params, and tags in MLflow-safe batch sizes."""
    metrics = metrics or []
    params = params or []
    tags = tags or []

    for i in range(0, len(params), 100):
        dst_client.log_batch(run_id, params=params[i : i + 100])
    for i in range(0, len(tags), 100):
        dst_client.log_batch(run_id, tags=tags[i : i + 100])
    for i in range(0, len(metrics), 1000):
        dst_client.log_batch(run_id, metrics=metrics[i : i + 1000])


def migrate_run(
    src_client: MlflowClient,
    dst_client: MlflowClient,
    src_run,
    dst_exp_id: str,
    src_uri: str,
) -> tuple[str, int, int]:
    """Migrate a single run including full metric history and artifacts."""
    src_run_id = src_run.info.run_id

    existing = find_migrated_run(dst_client, dst_exp_id, src_run_id)
    if existing is not None:
        if existing.data.tags.get("migration_complete") == "true":
            return "skipped", 0, 0
        # Incomplete previous attempt: delete and re-migrate cleanly
        dst_client.delete_run(existing.info.run_id)

    run_name = src_run.info.run_name or src_run.data.tags.get("mlflow.runName")
    dst_run = dst_client.create_run(
        experiment_id=dst_exp_id,
        start_time=src_run.info.start_time,
        run_name=run_name,
    )
    dst_run_id = dst_run.info.run_id

    try:
        # 1. Params
        params = [
            Param(key=k, value=str(v))
            for k, v in src_run.data.params.items()
        ]

        # 2. Tags (preserve user tags + useful mlflow tags, add migration metadata)
        skip_tags = {"mlflow.runId", "mlflow.experimentId"}
        tags = [
            RunTag(key=k, value=str(v))
            for k, v in src_run.data.tags.items()
            if k not in skip_tags
        ]
        tags.append(RunTag("migrated_from_run_id", src_run_id))
        tags.append(RunTag("migrated_from_uri", src_uri))

        # 3. Full metric history for every metric key
        all_metrics: list[Metric] = []
        for metric_key in src_run.data.metrics.keys():
            history = src_client.get_metric_history(src_run_id, metric_key)
            for m in history:
                all_metrics.append(
                    Metric(
                        key=m.key,
                        value=float(m.value),
                        timestamp=int(m.timestamp),
                        step=int(m.step),
                    )
                )

        log_batch_chunked(
            dst_client,
            dst_run_id,
            metrics=all_metrics,
            params=params,
            tags=tags,
        )

        # 4. Artifacts
        artifact_count = 0
        top_artifacts = src_client.list_artifacts(src_run_id)
        if top_artifacts:
            with tempfile.TemporaryDirectory(prefix=f"mlflow_mig_{src_run_id}_") as tmp_dir:
                local_dir = src_client.download_artifacts(src_run_id, "", tmp_dir)
                local_path = Path(local_dir)
                files = [p for p in local_path.rglob("*") if p.is_file()]
                artifact_count = len(files)
                if artifact_count > 0:
                    dst_client.log_artifacts(dst_run_id, str(local_path))

        # 5. Finalize status & end_time
        dst_client.set_terminated(
            dst_run_id,
            status=src_run.info.status,
            end_time=src_run.info.end_time,
        )
        dst_client.set_tag(dst_run_id, "migration_complete", "true")
        return "migrated", len(all_metrics), artifact_count

    except Exception:
        # Clean up partial run on failure so resume is clean
        try:
            dst_client.delete_run(dst_run_id)
        except Exception:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Migrate all MLflow experiments, runs, metrics, and artifacts from DagsHub to another MLflow server."
    )
    parser.add_argument(
        "--repo-owner", default="ayasy-el", help="DagsHub repo owner"
    )
    parser.add_argument(
        "--repo-name", default="FedCAN-IDS", help="DagsHub repo name"
    )
    parser.add_argument(
        "--dst-uri",
        default="http://localhost:5000",
        help="Destination MLflow tracking URI",
    )
    parser.add_argument(
        "--exp-prefix",
        default="ayasy/",
        help="Prefix to add to destination experiment names",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Optional single experiment name to migrate",
    )
    parser.add_argument(
        "--include-deleted",
        action="store_true",
        help="Include deleted experiments/runs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only list what would be migrated",
    )
    args = parser.parse_args()

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "120")
    os.environ.setdefault("MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT", "600")
    dagshub.init(
        repo_owner=args.repo_owner,
        repo_name=args.repo_name,
        mlflow=True,
    )
    src_uri = mlflow.get_tracking_uri()
    print(f"Source URI     : {src_uri}")
    print(f"Destination URI: {args.dst_uri}")

    src_client = MlflowClient(tracking_uri=src_uri)
    dst_client = MlflowClient(tracking_uri=args.dst_uri)

    view_type = ViewType.ALL if args.include_deleted else ViewType.ACTIVE_ONLY
    experiments = src_client.search_experiments(view_type=view_type)
    if args.experiment:
        experiments = [e for e in experiments if e.name == args.experiment]

    print(f"Found {len(experiments)} experiments to process.\n")

    total_migrated = 0
    total_skipped = 0
    total_failed = 0
    start_ts = time.time()

    for exp_idx, exp in enumerate(experiments, start=1):
        runs = get_all_runs(src_client, exp.experiment_id, view_type=view_type)
        prefix = args.exp_prefix or ""
        dst_exp_name = (
            exp.name
            if not prefix or exp.name.startswith(prefix)
            else f"{prefix}{exp.name}"
        )
        print(
            f"[{exp_idx}/{len(experiments)}] Experiment: '{exp.name}' -> '{dst_exp_name}' "
            f"(src_id={exp.experiment_id}, runs={len(runs)})"
        )
        if args.dry_run:
            continue

        dst_exp_id = get_or_create_experiment(dst_client, dst_exp_name, exp.tags or {})
        for run_idx, run in enumerate(runs, start=1):
            run_label = run.info.run_name or run.info.run_id[:8]
            last_exc = None
            for attempt in range(1, 3):
                try:
                    status, n_metrics, n_artifacts = migrate_run(
                        src_client, dst_client, run, dst_exp_id, src_uri
                    )
                    if status == "skipped":
                        total_skipped += 1
                        print(f"  [{run_idx}/{len(runs)}] SKIP {run.info.run_id} ({run_label})")
                    else:
                        total_migrated += 1
                        print(
                            f"  [{run_idx}/{len(runs)}] OK   {run.info.run_id} ({run_label}) "
                            f"| metrics={n_metrics}, artifacts={n_artifacts}"
                        )
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < 2:
                        print(
                            f"  [{run_idx}/{len(runs)}] RETRY {run.info.run_id} ({run_label}): {exc}"
                        )
                        time.sleep(3)
            if last_exc is not None:
                total_failed += 1
                print(
                    f"  [{run_idx}/{len(runs)}] FAIL {run.info.run_id} ({run_label}): {last_exc}"
                )

    elapsed = time.time() - start_ts
    print("\n=== Migration Summary ===")
    print(f"Migrated: {total_migrated}")
    print(f"Skipped : {total_skipped}")
    print(f"Failed  : {total_failed}")
    print(f"Elapsed : {elapsed:.1f}s")


if __name__ == "__main__":
    main()
