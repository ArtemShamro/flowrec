# Fixed-ω DB reproduction using Danil's code

This package reproduces the **Fixed ω** line in the DB trade-off plot with
Danil's `classic_full.py`. It trains a separate TIGER for each fixed reward
weight and does **not** pass an ω vector into TIGER. It uses his historical
protocol: validation NDCG@5 at beam 5, test beam 20, seen items allowed, seeds
42/43/44.

The clone is expected at `mogfn/flowrec`. Its code is used unchanged; the
package only supplies a prepared input bundle, launch files, and a plot
aggregator.

## Why the graph is fixed-ω

`configs/mogfn/fixed_050.args` contains:

```text
--tau=8
--fixed-omega=0.5
--historical-beam
```

`--fixed-omega` sets `conditional=False` and `architecture={"fixed_omega": ω}`.
There is no preference vector in TIGER. The brown **Fixed ω** line is exactly
this experiment at weights 0, 0.25, 0.5, 0.75, and 1.

The green **MOGFN** line in the reference image is a different (conditional)
run: it passes ω into the model and is not produced by this package.

## Prepared data

A verified Beauty LOO bundle is already present at:

```text
mogfn/flowrec/artifacts/beauty/inputs/beauty
```

It contains 12,101 items, 22,363 users, 131,413 training examples, and the
matching semantic IDs and LOO splits. It was built with Danil's
`scripts/mor_amazon.inputs` from the Beauty 2014 raw files in this workspace.
The workspace raw files expose `verified_purchase`; Danil's preparation code
expects a boolean `verified` column for the explicit Beauty filter. The
prepared bundle therefore includes `verified = verified_purchase` (all source
rows are verified); the resulting manifest and split counts match the original
Beauty protocol. If you prepare from the original Danil raw package, no alias
is needed.

If the bundle is absent on another machine, prepare it with the original
Danil raw package:

```bash
cd mogfn/flowrec
python -m scripts.mor_amazon.inputs \
  --dataset beauty \
  --root artifacts/beauty \
  --archive . \
  --raw "$RAW_PACKAGE"
```

The `scripts/beauty_conditional` train/eval code expects this prepared root.

## Fixed-ω smoke (optional, CPU)

```bash
cd mogfn/flowrec
../../.venv/bin/python -m scripts.beauty_conditional.classic_full \
  @configs/mogfn/fixed_050.args \
  --device cpu \
  --root artifacts/beauty \
  --output artifacts/beauty/smoke-fixed \
  --smoke
```

This uses one seed, 64 training examples, 8 validation histories, and one
epoch. It was run successfully; it is not a full result.

## Full fixed-ω runs

From the repository root:

```bash
mkdir -p artifacts/mogfn-fixed-repro/logs
sbatch artifacts/mogfn-fixed-repro/run_fixed.slurm
```

The array has five elements, one per value in
`artifacts/mogfn-fixed-repro/weights.txt`. Each job runs Danil's
`classic_full.py` with `--historical-beam`, `--tau=8`, and its fixed ω.
Because `classic_full.py` owns the full protocol, one invocation trains both
`F1_db` and `F1_prefix_ce` for seeds 42, 43, and 44. Outputs are written to:

```text
artifacts/beauty/fixed/omega-<omega>/seed-<seed>/F1_db
artifacts/beauty/fixed/omega-<omega>/seed-<seed>/F1_prefix_ce
```

The reference graph uses the DB cell; the PrefixCE runs are produced as part
of Danil's default recipe and can be ignored for this figure.

## Test evaluation

Wait until all five training jobs finish, then:

```bash
sbatch artifacts/mogfn-fixed-repro/test_fixed.slurm
```

Each job evaluates the completed training directory with Danil's
`pareto_test.py` and writes:

```text
artifacts/beauty/test-fixed/omega-<omega>/points.json
```

Use `--dependency=afterok:<training_job_id>` if the cluster requires an
explicit dependency.

## Plot

After all five test jobs have completed:

```bash
.venv/bin/python artifacts/mogfn-fixed-repro/plot_fixed_db.py
```

The script reads the five `points.json` files, takes the DB rows for seeds
42/43/44, averages the three seeds, and writes:

```text
artifacts/mogfn-fixed-repro/fixed_db_points.csv
artifacts/mogfn-fixed-repro/fixed_db_tradeoff.png
```

The plot is `NDCG@10` vs `Coverage@10`, with labels 0, 0.25, 0.5, 0.75, 1,
matching the brown Fixed ω line in the reference image.

## Optional MOGFN comparison

Only if the green MOGFN line is also wanted, run the conditional recipe with
the same historical protocol:

```bash
cd mogfn/flowrec
python -m scripts.beauty_conditional.classic_full \
  @configs/mogfn/output_concat.args \
  --root artifacts/beauty \
  --output artifacts/beauty/output_concat

python -m scripts.beauty_conditional.pareto_test \
  --base artifacts/beauty --root artifacts/beauty \
  --training output_concat \
  --recommendations-output artifacts/beauty/test-output_concat
```

That path passes ω into the model, so it is not the fixed-ω experiment.
