# EXP2 — curriculum ablations for weighted-rewards TIGER fine-tuning

Forty independent TIGER fine-tuning runs: Beauty × five fixed
relevance/novelty weights × two objectives × two samplers × two negative counts × one reward power × one seed (42). The package reuses the existing TIGER
model, reward components, GFlow trainer, reward-cache builder, and evaluation
helpers; it does not modify `flowrec/`.

## Grid

`sweep.json` is a compact declarative specification. It contains the dataset,
reward-weight combinations, objectives, and seeds; `run.py` expands their
Cartesian product into one deterministic SLURM array entry per combination.
`rel` is the weight of the SASRec reward, `nov` the weight of novelty.

Each sweep declares a filesystem-safe `series_name`. This namespace isolates
repeated launches: run artifacts are stored under
`runs/<series_name>/<run_id>/<tag>/`, and the exact sweep is copied to
`runs/<series_name>/sweep_<series_name>.json`. Use a new `series_name` for a
different sweep definition; reusing a name with changed sweep contents is
rejected.

| Parameter | Values |
| --- | --- |
| Dataset | `beauty` |
| SASRec weight | `0.00`, `0.25`, `0.50`, `0.75`, `1.00` |
| Novelty weight | `1.00`, `0.75`, `0.50`, `0.25`, `0.00` |
| Objective | `tb`, `db` |
| Seed | `42` |
| Sampler | `sasrec_curriculum`, `random` |
| Negative candidates | `10`, `50` |
| Reward power | `1` |

The run ID also encodes sampler, negative count, and reward power, for example
`beauty_rel0.5_nov0.5_tb_sasrec_curriculum_k10_p1_seed43`.

## Approved protocol

- Reward: `R = w_rel * sigmoid(SASRec score) + w_nov * R_novelty`,
  followed by the GFlow positive floor `1e-6`. Components use `normalize: none`
  and equal mixture weights per run; no batch normalization, no product of
  rewards, no log-reward sum.
- SASRec transform: `sigmoid`, temperature 1.0, score shift 0.0, reward scale
  1.0, reward epsilon 1e-6. The teacher is frozen and is used by the
  SASRec curriculum sampler arm.
- Novelty: smoothed training-catalog popularity with `delta: 1.0`,
  `normalization: minmax`, and `reward_epsilon: 1e-6`. Counts are computed from
  the training split only; the resulting item reward table is reused for every
  batch.
- Objective: DB or TB, SFT + GFlow, target gradient ratio rho = 1.0, calibration
  batches 5, calibration seed 1234, calibration epsilon 1e-12.
- Sampler ablation: SASRec curriculum or uniform random catalog sampling. The
  SASRec curriculum uses 10 epochs of the fine-tuning examples and temperature
  1.0; random sampling has no curriculum. K is swept over 10 and 50 negatives.
- The current sweep uses reward power `1`; the cached mixed reward is
  transformed as `R^power` before it is consumed by GFlow. The generator can be
  extended with additional powers when that ablation is enabled again.
- Schedule from `configs/exp2-tuned-params/finetune_base_matched.json`: lr
  3e-5, weight decay 0.01, effective batch 2048 (32 × 64), max epochs 500,
  validation every epoch, monitor `val/sft/ndcg@5` (maximize), patience 5 after a
  10-epoch warmup, initial validation enabled, max grad norm 0.5, fp16 AMP.
- Final evaluation: the existing constrained beam evaluation on validation and
  test with 20 beams and k ∈ {5, 10, 20}. Test metrics never select a
  checkpoint. Comet is disabled.
- Every run starts from the same dataset-specific exp2 initial TIGER
  checkpoint. A run is never initialized from another grid point.

The fixed protocol and the two dataset templates are in `base_config.json`.
Validation NDCG is used for checkpoint selection and early stopping. Only the
best model is written (`best.pt`); final metrics are evaluated after reloading
that checkpoint. The 40 grid rows are in `sweep.json`. `run.py` resolves one complete
configuration in memory and stores it in the run's `input_config.json` and
`resolved_config.json`.

## Files

| File | Purpose |
| --- | --- |
| `build_grid.py` | Regenerates `base_config.json` and the deterministic `sweep.json` from exp2 configs. |
| `base_config.json` | One file with the shared protocol and dataset-specific templates. |
| `sweep.json` | Compact sweep axes; expanded at startup into 40 deterministic array rows. |
| `run.py` | Resolves one sweep index per invocation; modes: preflight, validate, train, probe. |
| `preflight_all.sh` | Runs file preflight for all sweep entries; exits non-zero if any asset is missing. |
| `run_smoke.slurm` | Runs one GPU-backed preflight and model/data validation before an array submission. |
| `run_array.slurm` | One SLURM array element per sweep entry. |
| `plot_probe.py` | Adds linear/log probability histograms to one-prefix probe outputs. |
| `aggregate_results.py` | Reads finished per-run records into one CSV after jobs complete. |

## Status and preflight

The current grid uses Beauty and its initial TIGER/SASRec checkpoints.

Run this before submitting anything:

```bash
cd artifacts/exp2-curriculum_ablations
./preflight_all.sh
```

A single cell can be checked without loading models:

```bash
../../.venv/bin/python run.py --index 2 --mode preflight
# or, after activating the cluster environment:
python run.py --index 2 --mode preflight
```

Model/data compatibility (semantic-ID uniqueness, duplicate IDs, init NLL,
frozen-teacher sanity NDCG) is checked by:

```bash
python run.py --index 0 --mode validate --device cuda
```

That is the mode to use to confirm the Beauty checkpoint, semantic-ID table,
and teacher agree before starting its grid.

On the cluster, the same check can run as a short single-node SLURM job:

```bash
sbatch artifacts/exp2-curriculum_ablations/run_smoke.slurm
# Use another Beauty sweep row, for example index 20:
sbatch --export=ALL,SMOKE_INDEX=20 artifacts/exp2-curriculum_ablations/run_smoke.slurm
```

The smoke job requests one GPU, loads the selected datamodule and checkpoints,
and exits before reward-cache construction or training.

## One run

From `artifacts/exp2-curriculum_ablations` with the project environment active:

```bash
python run.py --index 2 --mode train --device cuda --tag local-test
```

`run.py` writes to `runs/<series_name>/<run_id>/<tag>/`. The tag must be unique; an existing
directory is rejected rather than overwritten. `--mode train` builds the
per-run reward cache, calibrates the GFlow weight once at the init checkpoint,
fine-tunes while saving the best validation checkpoint, reloads that checkpoint,
and writes validation/test beam-20 metrics from it. A full run can take a long
time; do not split it into segments.

Before training starts, `run.py` runs the same init-NLL and SASRec-teacher
sanity guards as the matched exp4 protocol and records them in
`resolved_config.json`. A mismatch raises instead of fine-tuning noise.

## Array launch

Submit one job-array element per grid point. The launcher finds its own
directory, so it can be submitted from the repository root:

```bash
sbatch artifacts/exp2-curriculum_ablations/run_array.slurm
```

The `logs/<series_name>/` directory must exist before submission:

```bash
mkdir -p artifacts/exp2-curriculum_ablations/logs/exp2-curriculum_ablations
```

`run_array.slurm` defaults to indices 0–39, one V100-class GPU, 8 CPUs, 32 GB,
and 8 hours. The 8-hour limit leaves room for reward-cache construction and
validation around the approximately five-hour training estimate.
Override resources and concurrency on the command line; `%2` limits concurrent
array elements:

```bash
sbatch --array=0-5%2 run_array.slurm
sbatch --array=0-39%3 --mem=48G --time=10:00:00 run_array.slurm
sbatch --array=7 run_array.slurm
```

The launcher runs preflight before training, creates a unique tag from the job
and array IDs, sets the working directory, and propagates a non-zero Python
exit code. SLURM logs are `logs/<series_name>/<job>_<array>.out` and `.err`; each
array element has a separate log path under `logs/<series_name>/` including
both IDs. If `series_name` is changed in `sweep.json`, update the matching
SLURM output/error paths in `run_array.slurm` and `run_smoke.slurm` before
submission.

The job body itself contains no `sbatch` call; the user controls submissions
and resources. The agent does not submit jobs.

## Full-catalog fixed-history probe

`run.py --mode probe --index <i>` runs the existing
`scripts/gflow_full_catalog_one_prefix_probe.py` for the first training example
(`task01.probe_example_index = 0`) with the run's actual mixed reward:
1000 steps, evaluation every 100 steps, score/train chunks of 32, and the
selected DB objective, using the init checkpoint. PrefixCE is not supported by
the standalone probe script. Outputs go to `runs/<series_name>/<run_id>/<tag>/probe/`.

The run also writes `probe_selection.json` with the selected train split,
example index, user, exact history item IDs and semantic IDs, target, catalog
size, and semantic-ID offset. The shared probe persists at most the top 500
reward-ranked items. Its `trace.jsonl` contains the full-catalog KL/TV
trajectory, and `plot_probe.py` adds linear and log probability histograms for
the saved rows plus a JSON record of bin edges and mass coverage. The shared
probe writes target/model probabilities and full-catalog masses; the histogram
scope is explicitly the saved reward head, not the full model distribution.

Probe mode needs a full train-length reward cache. It builds one by default;
to reuse a cache from an earlier training run with the identical data/reward
configuration:

```bash
python run.py --index 2 --mode probe --device cuda \
    --tag probe-from-cache \
    --cache-path runs/<series_name>/<run_id>/<probe-tag>/reward_cache
```

The probe is a standalone one-example fitting diagnostic, not an evaluation of
the multi-user fine-tuned model. To probe a fine-tuned checkpoint, invoke
`scripts/gflow_full_catalog_one_prefix_probe.py` directly with the checkpoint
path and the same reward cache.

## Results and aggregation

Each training run writes:

- `input_config.json` — resolved absolute-path input config.
- `provenance.json` — git commit, SHA-256 of input assets/config/scripts, and GPU.
- `baseline_metrics.json` — initial TIGER and frozen SASRec validation/test metrics.
- `calibration.json` — the chosen GFlow weight and gradient statistics.
- `resolved_config.json` — config, trainer, GFlow, calibration, sanity checks, and baselines.
- `training_history.json` — per-epoch history.
- `checkpoints/best.pt` — best validation checkpoint; `last.pt` is not written.
- `final_metrics.json` — selected TIGER validation/test HR, NDCG, Coverage, ARP at k=5/10/20, plus the initial TIGER and SASRec baselines.
- `result.json` — completion marker with the selected best checkpoint and metrics.
- `training_log.jsonl` — existing JSONL experiment log.

After all jobs finish, aggregate without concurrent writers:

```bash
python aggregate_results.py --output results_summary.csv
```

The aggregator reads per-run `result.json`, `calibration.json`, and probe
summaries; it never rewrites a shared result file during training. Training
Validation metrics control early stopping; test metrics are only reported.

Component-reward measurements available through the current interfaces are the
per-batch component means printed by the reward-cache builder and the cache
statistics temporarily stored in the per-component `reward_factors/*/manifest.json`
files and factor tensors
(`full_rewards`, `reward_sum`, `reward_effective_items`, `reward_entropy`,
`reward_max`, and target rows/ranks). The final `final_metrics.json` uses the
existing ranking evaluation and does not add a separate per-component reward
table; the probe metadata records its own component means. For a normal
`train` run, the internally created `reward_factors/` directory is removed automatically
after training and final evaluation. A cache supplied with `--cache-path` is
never removed.

## Reproducibility

Regenerate configs with:

```bash
python build_grid.py
```

Then record hashes of the package before copying it to the cluster:

```bash
find . -type f -not -path './runs/*' -not -path './logs/*' \
  -not -path './__pycache__/*' -not -name 'SHA256SUMS' -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS
```

The run-level `provenance.json` records the git commit and hashes of the
actual copied scripts and inputs for each launch. Generated `runs/` and `logs/`
directories are ignored by git; the package definitions can be versioned.
