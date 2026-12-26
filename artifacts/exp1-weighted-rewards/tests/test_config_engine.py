from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import config_engine as ce  # noqa: E402
import run  # noqa: E402


def synthetic():
    base = {
        "version": 2,
        "config": {
            "seed": 1,
            "task01": {"weights": [0.5, 0.5]},
            "method": {
                "reward": {
                    "components": [
                        {"name": "a", "weight": "${task01.weights.0}"},
                        {"name": "b", "weight": "${task01.weights.1}"},
                    ]
                }
            },
        },
    }
    sweep = {
        "version": 2,
        "series_name": "unit",
        "overrides": {"seed": 7},
        "grid": {
            "task01.weights": [[0.0, 1.0], [0.25, 0.75]],
            "seed": [1, 2],
        },
        "grid_order": ["task01.weights", "seed"],
        "run_id_template": "w{task01.weights.0:g}_{index:02d}",
        "columns": {"relevance_weight": "task01.weights.0", "seed": "seed"},
    }
    return base, sweep


def test_grid_order_columns_and_interpolation():
    base, sweep = synthetic()
    rows = list(ce.expand_configs(base, sweep))
    assert [row["run_id"] for _, _, row in rows] == ["w0_00", "w0_01", "w0.25_02", "w0.25_03"]
    assert [row["columns"]["relevance_weight"] for _, _, row in rows] == [0.0, 0.0, 0.25, 0.25]
    assert [row["columns"]["seed"] for _, _, row in rows] == [1, 2, 1, 2]
    assert rows[0][1]["method"]["reward"]["components"][0]["weight"] == 0.0
    assert rows[0][1]["method"]["reward"]["components"][1]["weight"] == 1.0


def test_cases_and_duplicate_ids():
    base, sweep = synthetic()
    sweep.pop("run_id_template")
    sweep["cases"] = [{"task01.weights": [1.0, 0.0]}, {"task01.weights": [0.0, 1.0]}]
    sweep["grid"] = {"seed": [1]}
    sweep["grid_order"] = ["seed"]
    sweep["columns"] = {"relevance_weight": "task01.weights.0"}
    rows = list(ce.expand_configs(base, sweep))
    assert [row["columns"]["relevance_weight"] for _, _, row in rows] == [1.0, 0.0]
    assert [row["run_id"] for _, _, row in rows] == ["run-0000", "run-0001"]


def test_missing_reference_is_reported():
    base, sweep = synthetic()
    base["config"]["method"]["reward"]["components"][0]["weight"] = "${task01.missing}"
    with pytest.raises(KeyError):
        list(ce.expand_configs(base, sweep))


def test_current_config_has_consistent_active_weights():
    base = ce.read(run.BASE_PATH)
    sweep = ce.read(run.SWEEP_PATH)
    rows = ce.grid_rows(base, sweep)
    assert rows
    assert len({row["run_id"] for row in rows}) == len(rows)
    for index, config, row in ce.expand_configs(base, sweep):
        assert row["index"] == index
        config = run.filter_zero_weight_components(config)
        components = config["method"]["reward"]["components"]
        assert components
        assert all(float(component["weight"]) > 0 for component in components)
        assert math.isclose(sum(float(component["weight"]) for component in components), 1.0)
