#!/usr/bin/env python3
"""Plot probability histograms saved by one fixed-history probe run."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Probe produced no rows: {path}")
    target = np.asarray([float(row["reward_prob"]) for row in rows], dtype=np.float64)
    model = np.asarray([float(row["model_prob"]) for row in rows], dtype=np.float64)
    return rows, target, model


def histogram(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return counts.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_dir", type=Path)
    args = parser.parse_args()
    probe_dir = args.probe_dir
    rows, target, model = read_rows(probe_dir / "final_top_items.csv")
    summary = {}
    if (probe_dir / "summary.json").is_file():
        summary = json.loads((probe_dir / "summary.json").read_text(encoding="utf-8"))

    all_values = np.concatenate([target, model])
    linear_max = float(all_values.max()) if all_values.size else 1.0
    if not np.isfinite(linear_max) or linear_max <= 0.0:
        linear_max = 1.0
    linear_edges = np.linspace(0.0, linear_max, 41)
    positive = all_values[all_values > 0.0]
    if positive.size:
        log_floor = max(float(positive.min()), 1e-12)
        log_max = max(float(positive.max()), log_floor * 1.0000001)
        log_edges = np.geomspace(log_floor, log_max, 41)
    else:
        log_floor = log_max = 1.0
        log_edges = np.geomspace(1e-12, 1.0, 41)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), constrained_layout=True)
    for column, (label, values) in enumerate((("target", target), ("model", model))):
        ax = axes[0, column]
        ax.hist(values, bins=linear_edges, color="#3b6ea5", alpha=0.85)
        ax.set_title(f"{label} probability, {len(values)} top reward-ranked items")
        ax.set_xlabel("Probability (dimensionless, linear scale)")
        ax.set_ylabel("Item count")
        ax.grid(alpha=0.25)

        ax = axes[1, column]
        kept = values[values > 0.0]
        ax.hist(kept, bins=log_edges, color="#3b6ea5", alpha=0.85)
        ax.set_xscale("log")
        ax.set_title(f"{label} probability, positive items only ({kept.size})")
        ax.set_xlabel("Probability (dimensionless, logarithmic scale)")
        ax.set_ylabel("Item count")
        ax.grid(alpha=0.25)

    fig.suptitle(
        f"Fixed-history probe: probabilities over the top-{len(rows)} reward-ranked items\n"
        "(the shared probe persists at most 500 rows; this is not a full-catalog histogram of model mass)"
    )
    output = probe_dir / "probe_probability_histograms.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)

    metadata = {
        "source": str(probe_dir / "final_top_items.csv"),
        "rows_used": len(rows),
        "scope": "top-500 reward-ranked items persisted by the shared probe",
        "units": "probability (dimensionless)",
        "histogram_y_units": "number of items",
        "linear_bins": {"count": 40, "edges": linear_edges.tolist()},
        "log_bins": {
            "count": 40,
            "edges": log_edges.tolist(),
            "excluded_nonpositive": {
                "target": int(np.sum(target <= 0.0)),
                "model": int(np.sum(model <= 0.0)),
            },
        },
        "mass_in_saved_rows": {
            "target": float(target.sum()),
            "model": float(model.sum()),
        },
        "full_catalog_probe_final": summary.get("final"),
    }
    (probe_dir / "probe_probability_histograms.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"plot": str(output), "histograms": str(probe_dir / "probe_probability_histograms.json")}))


if __name__ == "__main__":
    main()
