#!/usr/bin/env python3
"""Aggregate Danil's fixed-omega DB test points into the Fixed-ω line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PACKAGE = Path(__file__).resolve().parent
OUTER_ROOT = PACKAGE.parents[1]


def read_weights(path: Path) -> list[float]:
    return [float(line.strip()) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTER_ROOT / 'mogfn/flowrec/artifacts/beauty')
    parser.add_argument('--weights-file', type=Path, default=PACKAGE / 'weights.txt')
    parser.add_argument('--output', type=Path, default=PACKAGE)
    args = parser.parse_args()

    rows = []
    for omega in read_weights(args.weights_file):
        path = args.root / 'test-fixed' / f'omega-{omega:g}' / 'points.json'
        if not path.is_file():
            print(f'WARNING: missing {path}')
            continue
        points = json.loads(path.read_text(encoding='utf-8'))
        for point in points:
            if point.get('method') != 'db':
                continue
            rows.append({
                'omega': float(point.get('fixed_omega', omega)),
                'seed': int(point['seed']),
                'ndcg10': float(point['ndcg10']),
                'coverage10': float(point['coverage10']),
                'arp10': float(point.get('arp10', float('nan'))),
                'path': str(path),
            })
    if not rows:
        raise SystemExit('No DB fixed-omega test points found. Run test_fixed.slurm first.')

    points = pd.DataFrame(rows).drop_duplicates(['omega', 'seed'], keep='last')
    summary = (points.groupby('omega', as_index=False)
               .agg(n_seeds=('seed', 'nunique'),
                    ndcg10_mean=('ndcg10', 'mean'), ndcg10_std=('ndcg10', 'std'),
                    coverage10_mean=('coverage10', 'mean'), coverage10_std=('coverage10', 'std'),
                    arp10_mean=('arp10', 'mean')))
    summary = summary.sort_values('omega')
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / 'fixed_db_points.csv', index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(summary['coverage10_mean'], summary['ndcg10_mean'], color='#92400e',
            marker='s', markersize=7, linewidth=1.4)
    for _, row in summary.iterrows():
        ax.annotate(f"{row['omega']:g}",
                    (row['coverage10_mean'], row['ndcg10_mean']),
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax.set(
        title='DB — Fixed ω\nBeauty 2014 / Test / Beam 20 / 3 seeds',
        xlabel='Coverage@10', ylabel='NDCG@10',
    )
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(args.output / 'fixed_db_tradeoff.png', dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False))
    print(f'Wrote {args.output / "fixed_db_points.csv"} and fixed_db_tradeoff.png')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
