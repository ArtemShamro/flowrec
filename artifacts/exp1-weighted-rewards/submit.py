#!/usr/bin/env python3
"""Submit one SLURM array element per expanded sweep row.

The array bounds and log namespace are derived from the fixed
base_config/sweep pair.  Editing only sweep.json is enough to change the grid;
this file and run_array.slurm stay unchanged.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Print the sbatch command without running it')
    parser.add_argument('--concurrency', type=int, default=None, help='SLURM %%N concurrency cap')
    parser.add_argument('--sbatch', default='sbatch', help='sbatch executable')
    parser.add_argument('--slurm-file', type=Path, default=PACKAGE / 'run_array.slurm')
    args = parser.parse_args()

    info = json.loads(subprocess.check_output(
        [sys.executable, str(PACKAGE / 'run.py'), '--mode', 'info'], text=True
    ))
    count = int(info['count'])
    if count <= 0:
        raise SystemExit('The sweep expanded to zero rows.')
    series = str(info['series_name'])
    logs = PACKAGE / 'logs' / series
    array = f'0-{count - 1}'
    if args.concurrency is not None:
        if args.concurrency <= 0:
            raise SystemExit('--concurrency must be positive.')
        array += f'%{args.concurrency}'
    command = [
        args.sbatch,
        f'--array={array}',
        f'--output={logs}/%A_%a.out',
        f'--error={logs}/%A_%a.err',
        str(args.slurm_file),
    ]
    print(' '.join(shlex.quote(part) for part in command))
    if args.dry_run:
        return 0
    logs.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
