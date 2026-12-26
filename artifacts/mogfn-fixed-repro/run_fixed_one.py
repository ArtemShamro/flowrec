#!/usr/bin/env python3
"""Run Danil's fixed-omega recipe with only seed 42 and the DB cell."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    clone = Path(os.environ.get("MOGFN_CLONE", Path(__file__).parents[2] / "mogfn/flowrec"))
    sys.path.insert(0, str(clone))
    from scripts.beauty_conditional import classic_full

    classic_full.SEEDS = (42,)
    classic_full.CELLS = (("F1", "db"),)
    args = classic_full.parse_args()
    classic_full.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
