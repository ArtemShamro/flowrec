#!/usr/bin/env python3
"""Evaluate one fixed-omega quick-run directory with Danil's test code."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    clone = Path(os.environ.get("MOGFN_CLONE", Path(__file__).parents[2] / "mogfn/flowrec"))
    sys.path.insert(0, str(clone))
    from scripts.beauty_conditional import classic_full, pareto_test

    classic_full.SEEDS = (42,)
    classic_full.CELLS = (("F1", "db"),)
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--recommendations-output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1536)
    args = parser.parse_args()
    with pareto_test._lock(args.recommendations_output):
        pareto_test.evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
