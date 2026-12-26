#!/usr/bin/env python3
"""Aggregate per-run records after the array jobs have finished."""
import argparse
import csv
import json
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE))
from config_engine import read, validate_series_name  # noqa: E402
CORE_FIELDS = [
    "dataset", "series_name", "relevance_weight", "novelty_weight", "reward_function", "reward_power",
    "seed", "run_id", "tag", "kind",
    "status", "best_epoch", "best_metric", "checkpoint", "gflow_weight",
]
PROBE_FIELDS = (
    "step", "elapsed_sec", "kl_target_to_model", "tv_catalog_exact",
    "model_catalog_mass", "model_outside_mass", "target_effective_items",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PACKAGE / "results_summary.csv")
    parser.add_argument("--completed-only", action="store_true")
    args = parser.parse_args()

    sweep = read(PACKAGE / "sweep.json")
    series_name = validate_series_name(sweep.get("series_name"))
    grid_path = PACKAGE / "runs" / series_name / f"grid_{series_name}.json"
    if not grid_path.is_file():
        raise SystemExit(
            f"No grid snapshot at {grid_path}. The snapshot is created by "
            "run.py --mode validate/train; do not regenerate it from a changed sweep."
        )
    grid = read(grid_path)
    rows_by_id = {entry["run_id"]: entry for entry in grid["rows"]}
    rows = []
    runs_root = PACKAGE / "runs" / series_name
    for run_dir in sorted(runs_root.glob("*/*")):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.parent.name
        entry = rows_by_id.get(run_id, {})
        columns = entry.get("columns", {})
        row = {
            "dataset": columns.get("dataset", run_id.split("_rel")[0]),
            "relevance_weight": columns.get("relevance_weight"),
            "novelty_weight": columns.get("novelty_weight"),
            "reward_function": columns.get("reward_function"),
            "reward_power": columns.get("reward_power"),
            "seed": columns.get("seed"),
            "series_name": series_name,
            "run_id": run_id,
            "tag": run_dir.name,
        }
        result_path = run_dir / "result.json"
        probe_path = run_dir / "probe" / "summary.json"
        has_result = result_path.is_file()
        has_probe = probe_path.is_file()
        if has_result:
            result = read(result_path)
            row.update(status=result.get("status"), best_epoch=result.get("best_epoch"),
                best_metric=result.get("best_metric"), checkpoint=result.get("checkpoint"))
            for split, metrics in result.get("metrics", {}).items():
                for key, value in metrics.items():
                    row[f"{split}/{key}"] = value
        if has_probe:
            summary = read(probe_path)
            for phase in ("initial", "final"):
                for key in PROBE_FIELDS:
                    if key in summary.get(phase, {}):
                        row[f"probe_{phase}/{key}"] = summary[phase][key]
        calibration_path = run_dir / "calibration.json"
        if calibration_path.is_file():
            row["gflow_weight"] = read(calibration_path).get("fixed_gflow_weight")
        row["kind"] = "+".join(part for part, present in
            (("train", has_result), ("probe", has_probe)) if present) or "incomplete"
        if not has_result and "status" not in row:
            row["status"] = "incomplete"
        if args.completed_only and row["kind"] == "incomplete":
            continue
        rows.append(row)

    if not rows:
        print("No run directories found under", PACKAGE / "runs")
        return
    fields = CORE_FIELDS + sorted({key for row in rows for key in row} - set(CORE_FIELDS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
