#!/usr/bin/env python3
"""Import an experiment directory containing JSON run records into MLflow.

Expected layout::

    <experiment>/runs/<run_id>/<tag>/{result.json, training_log.jsonl, ...}

The importer is intentionally independent of the training code.  It can be
run on a workstation after results have been copied from a cluster.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterator

import mlflow
from mlflow.tracking import MlflowClient


_METRIC_KEY_RE = re.compile(r"[^A-Za-z0-9_.\-/ :]")
_PARAM_KEY_RE = re.compile(r"[^A-Za-z0-9_.\-/ :]")


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    return value if isinstance(value, dict) else {"value": value}


def flatten(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield scalar leaves from a JSON-compatible value."""
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from flatten(child, child_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from flatten(child, f"{prefix}.{index}")
    else:
        yield prefix, value


def clean_key(key: str, *, metric: bool) -> str:
    pattern = _METRIC_KEY_RE if metric else _PARAM_KEY_RE
    # MLflow accepts slash, dot, dash, colon and spaces, but not '@'.
    cleaned = pattern.sub("_", key.replace("@", "_at_"))
    return cleaned[:250] or "value"


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def scalar_params(config: dict[str, Any]) -> dict[str, str]:
    params: dict[str, str] = {}
    for key, value in flatten(config):
        if not key:
            continue
        if isinstance(value, (dict, list)):
            continue
        if value is None:
            continue
        text = str(value)
        params[clean_key(key, metric=False)] = text[:500]
    return params


def numeric_metrics(value: Any, prefix: str = "") -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, child in flatten(value, prefix):
        number = finite_number(child)
        if number is not None and key:
            metrics[clean_key(key, metric=True)] = number
    return metrics


def training_events(path: Path) -> Iterator[tuple[int, dict[str, float]]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(event, dict):
                continue
            step_value = event.get("global_step", event.get("step", line_number - 1))
            try:
                step = int(step_value)
            except (TypeError, ValueError):
                step = line_number - 1
            event_type = event.get("type")
            if event_type == "train_step":
                # These are per-batch observations. Keep them separate from
                # epoch aggregates, otherwise MLflow draws both series under
                # the same metric name and the chart becomes misleading.
                raw = {key: value for key, value in event.items()
                       if key not in {"global_step", "step", "epoch", "batch_idx",
                                      "optimizer_step", "type"}}
                metrics = {f"batch/{key}": value
                           for key, value in numeric_metrics(raw).items()}
            elif event_type == "epoch_end":
                # Trainer already prefixes keys inside these sections with
                # train/ and val/. Do not add another train/ or val/ prefix.
                metrics = {}
                for section in ("train", "val"):
                    payload = event.get(section)
                    if isinstance(payload, dict):
                        metrics.update(numeric_metrics(payload))
                for key in ("epoch_time_sec", "epoch_time_min"):
                    number = finite_number(event.get(key))
                    if number is not None:
                        metrics[f"system/{key}"] = number
            elif event_type == "val_end":
                raw = {key: value for key, value in event.items()
                       if key not in {"global_step", "step", "epoch", "batch_idx",
                                      "optimizer_step", "type"}}
                metrics = numeric_metrics(raw)
            elif event_type == "start_val":
                payload = event.get("val")
                metrics = numeric_metrics(payload) if isinstance(payload, dict) else {}
            else:
                # final_summary is already represented by result.json and is
                # deliberately not duplicated in the time-series metrics.
                metrics = {}
            if metrics:
                yield max(step, 0), metrics


def find_run_dirs(experiment_dir: Path) -> list[Path]:
    runs_root = experiment_dir / "runs"
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Expected a runs/ directory under {experiment_dir}")
    return sorted(path for path in runs_root.glob("*/*") if path.is_dir())


def sweep_metadata(experiment_dir: Path) -> dict[str, dict[str, Any]]:
    path = experiment_dir / "sweep.json"
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        rows = value
    elif isinstance(value, dict):
        datasets = value.get("dataset", value.get("datasets"))
        seeds = value.get("seed", value.get("seeds", []))
        objectives = value.get("objective", value.get("objectives", []))
        weights = value.get("reward_weights", value.get("weights", []))
        datasets = [datasets] if isinstance(datasets, str) else datasets
        rows = []
        if isinstance(datasets, list) and isinstance(seeds, list) and isinstance(objectives, list):
            for dataset in datasets:
                for pair in weights:
                    if isinstance(pair, dict):
                        pair = [pair.get("sasrec"), pair.get("novelty")]
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        continue
                    for objective in objectives:
                        for seed in seeds:
                            relevance, novelty = (float(pair[0]), float(pair[1]))
                            run_id = (f"{dataset}_rel{relevance:g}_nov{novelty:g}"
                                      f"_{objective}_seed{int(seed)}")
                            rows.append({"run_id": run_id, "dataset": dataset,
                                         "weights": [relevance, novelty],
                                         "objective": objective, "seed": int(seed)})
    else:
        return {}
    return {str(row["run_id"]): row for row in rows if isinstance(row, dict) and "run_id" in row}


def existing_run(client: MlflowClient, experiment_id: str, source_key: str) -> bool:
    escaped = source_key.replace("'", "\\'")
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.source_run_key = '{escaped}'",
        max_results=1,
    )
    return bool(runs)


def artifact_files(run_dir: Path, include_checkpoints: bool) -> list[Path]:
    files = [
        path for path in run_dir.iterdir()
        if path.is_file() and (path.suffix == ".json" or path.name == "training_log.jsonl")
    ]
    for path in (run_dir / "probe").glob("*") if (run_dir / "probe").is_dir() else []:
        if path.is_file() and path.suffix in {".json", ".csv", ".jsonl", ".png"}:
            files.append(path)
    if include_checkpoints:
        checkpoint_dir = run_dir / "checkpoints"
        if checkpoint_dir.is_dir():
            files.extend(path for path in checkpoint_dir.glob("*.pt") if path.is_file())
    return sorted(set(files))


def import_run(
    run_dir: Path,
    *,
    experiment_dir: Path,
    experiment_id: str,
    sweep: dict[str, dict[str, Any]],
    client: MlflowClient,
    include_checkpoints: bool,
    skip_existing: bool,
) -> str:
    run_id = run_dir.parent.name
    tag = run_dir.name
    source_path = str(run_dir.resolve())
    source_key = f"{run_id}/{tag}"
    if skip_existing and existing_run(client, experiment_id, source_key):
        return f"skipped {run_id}/{tag} (already imported)"

    resolved = read_json(run_dir / "resolved_config.json") if (run_dir / "resolved_config.json").is_file() else {}
    config = resolved.get("config", resolved)
    result = read_json(run_dir / "result.json") if (run_dir / "result.json").is_file() else {}
    final_metrics = read_json(run_dir / "final_metrics.json") if (run_dir / "final_metrics.json").is_file() else {}
    calibration = read_json(run_dir / "calibration.json") if (run_dir / "calibration.json").is_file() else {}
    sweep_row = sweep.get(run_id, {})

    params = scalar_params(config if isinstance(config, dict) else {})
    params.update({
        "source.run_id": run_id,
        "source.tag": tag,
        "source.experiment": experiment_dir.name,
        "source.path": source_path,
    })
    for key in ("dataset", "seed", "relevance_weight", "novelty_weight"):
        if key in sweep_row:
            value = sweep_row[key]
            params[f"sweep.{key}"] = str(value)
    weights = sweep_row.get("weights")
    if isinstance(weights, list) and len(weights) >= 2:
        params.setdefault("sweep.relevance_weight", str(weights[0]))
        params.setdefault("sweep.novelty_weight", str(weights[1]))

    metrics: dict[str, float] = {}
    if isinstance(result.get("metrics"), dict):
        metrics.update(numeric_metrics(result["metrics"], "final"))
    elif final_metrics:
        metrics.update(numeric_metrics(final_metrics, "final"))
    for key in ("best_epoch", "best_metric"):
        number = finite_number(result.get(key))
        if number is not None:
            metrics[f"run.{key}"] = number
    if calibration:
        number = finite_number(calibration.get("fixed_gflow_weight"))
        if number is not None:
            metrics["calibration.fixed_gflow_weight"] = number

    mlflow.start_run(run_name=f"{run_id}/{tag}")
    try:
        mlflow.set_tags({
            "source_run_path": source_path,
            "source_run_key": source_key,
            "run_id": run_id,
            "tag": tag,
            "status": str(result.get("status", "incomplete")),
        })
        mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        for step, event_metrics in training_events(run_dir / "training_log.jsonl"):
            mlflow.log_metrics(event_metrics, step=step)
        for path in artifact_files(run_dir, include_checkpoints):
            mlflow.log_artifact(str(path), artifact_path="run")
    finally:
        mlflow.end_run()
    return f"imported {run_id}/{tag}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path, help="Experiment directory containing runs/")
    parser.add_argument("--experiment-name", help="MLflow experiment name (defaults to directory name)")
    parser.add_argument("--tracking-uri", default=None, help="MLflow URI; defaults to MLFLOW_TRACKING_URI or local server")
    parser.add_argument("--include-checkpoints", action="store_true", help="Copy .pt files as MLflow artifacts")
    parser.add_argument("--no-skip-existing", action="store_true", help="Create duplicate runs when source paths already exist")
    parser.add_argument("--dry-run", action="store_true", help="List runs without contacting MLflow")
    args = parser.parse_args()

    experiment_dir = args.experiment_dir.expanduser().resolve()
    run_dirs = find_run_dirs(experiment_dir)
    if args.dry_run:
        for path in run_dirs:
            print(path)
        print(f"Found {len(run_dirs)} run directories")
        return

    tracking_uri = args.tracking_uri or __import__("os").environ.get(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
    )
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = args.experiment_name or experiment_dir.name
    mlflow.set_experiment(experiment_name)
    experiment = MlflowClient(tracking_uri).get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(f"Could not resolve MLflow experiment {experiment_name!r}")
    client = MlflowClient(tracking_uri)
    sweep = sweep_metadata(experiment_dir)
    print(f"Importing {len(run_dirs)} runs into {experiment_name!r} via {tracking_uri}")
    for run_dir in run_dirs:
        print(import_run(
            run_dir,
            experiment_dir=experiment_dir,
            experiment_id=experiment.experiment_id,
            sweep=sweep,
            client=client,
            include_checkpoints=args.include_checkpoints,
            skip_existing=not args.no_skip_existing,
        ))


if __name__ == "__main__":
    main()
