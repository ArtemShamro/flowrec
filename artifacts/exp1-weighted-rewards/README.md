# EXP1 — SASRec sigmoid reward TIGER fine-tuning

Fifteen independent TIGER fine-tuning runs: Beauty × five fixed
relevance/novelty weights × one Danil-compatible reward composition × three
objectives × one seed (42). The package reuses the existing TIGER
model, reward components, GFlow trainer, reward-cache builder, and evaluation
helpers; it does not modify `flowrec/`.

## Configuration model

The package is data-driven. There is no `build_grid.py` and no experiment
parameter values in the Python runner.

- `base_config.json` is one complete, fixed configuration in a version-2
  envelope: `{"version": 2, "config": {...}}`. Change a fixed base value here.
- `sweep.json` declares the effective series name, fixed `overrides`, and a
  Cartesian `grid` keyed by dotted config paths. `grid_order` fixes array-index
  order. `run_id_template` renders run IDs from resolved config paths (and
  `index`). `columns` maps display/aggregation columns to config paths.
- `run.py --mode info|count|list` expand the grid from `base_config` +
  `sweep`. `run.py --index N --mode preflight|validate|train|probe` resolves
  one row. The generic merge/interpolation/grid logic is in `config_engine.py`.
- A new fixed-value launch is a `base_config` edit; a new parameter-grid is a
  `sweep` edit. The runner, the SLURM file, and the submit helper need no
  per-grid changes.
- Reward component weights are references such as
  `${task01.weights.0}`; resolved zero-weight components are dropped
  generically. Arbitrary dataclass fields can be added under `method.sft`,
  `method.gflow`, `training`, `task01.sampler`, etc. without editing Python.
- Field ownership for overlapping values: set sampler behavior (`mode`,
  `num_negatives`, `temperature`, `include_positive`, `exclude_history`,
  `curriculum_epochs`) under `task01.sampler`; the runner derives
  `GFlowConfig.num_negative_samples`, `candidate_sampling_temperature`, and
  `easy_negative_steps` from it. `method.gflow.candidate_sampler` is the
  method's candidate-sampler label (currently `sasrec`), distinct from
  `task01.sampler.mode`. `method.reward.power` is the single source for the
  composed-reward power and the GFlow cache power. Conflicting duplicate
  values are rejected.

`sweep.json` currently declares the Beauty series with five fixed
relevance/novelty weights, one Danil-compatible reward composition, three
objectives, and seed 42:

| Parameter | Values |
| --- | --- |
| Dataset | `beauty` |
| SASRec weight | `0.00`, `0.25`, `0.50`, `0.75`, `1.00` |
| Novelty weight | `1.00`, `0.75`, `0.50`, `0.25`, `0.00` |
| Reward function | `multiply` |
| SASRec transform | `sigmoid` |
| Reward tau / power | `8` |
| Objective | `prefix_ce`, `tb`, `db` |
| Seed | `42` |

`rel` is the weight of the SASRec reward, `nov` the weight of novelty. The run
ID encodes the dataset, exact weights, reward function, power, objective, and
seed, for example
`beauty_rel0.5_nov0.5_multiply_power8_prefix_ce_seed42`.

Each sweep declares a filesystem-safe `series_name`. Run artifacts are stored
under `runs/<series_name>/<run_id>/<tag>/`. A series locks the exact
`base_config`, `sweep`, and derived grid in
`runs/<series_name>/{base_config,sweep,grid}_<series_name>.json`; reusing a
series with different contents is rejected. Use a new `series_name` for a
different base or sweep.

## Approved protocol

- Reward components: SASRec uses `sigmoid(score)` with temperature 1.0,
  score shift 0.0, reward scale 1.0, and reward epsilon 1e-6. Novelty uses the
  training-catalog `minmax` reward. The fixed composition is
  `(Rel^w_rel * Nov^w_nov)^8`, which is equivalent to Danil's stable
  log-space implementation `8 * (w_rel * log(Rel) + w_nov * log(Nov))`.
  Component values are floored at `1e-6` before the logarithm/exponentiation.
- The teacher is frozen and is also used by the fixed SASRec curriculum sampler.
- Novelty: smoothed training-catalog popularity with `delta: 1.0`,
  `normalization: minmax`, and `reward_epsilon: 1e-6`. Counts are computed from
  the training split only; the resulting item reward table is reused for every
  batch.
- Objective: PrefixCE, TB, or DB, SFT + GFlow, target gradient ratio rho = 1.0, calibration
  batches 5, calibration seed 1234, calibration epsilon 1e-12.
- For DB and PrefixCE the GFlow target and the policy softmax exclude the
  example's observed history and renormalize over the remaining catalogue
  (Danil's eligible-mask / EligibleTrie); the SFT target is unchanged.
- Sampler: SASRec curriculum, 10 epochs of the fine-tuning examples,
  K = 3 negatives, temperature 1.0.
- Schedule from `configs/exp2-tuned-params/finetune_base_matched.json`: lr
  5e-5, weight decay 0.01, effective batch 2048 (32 × 64), max epochs 500,
  validation every epoch, monitor `val/sft/ndcg@5` (maximize), patience 5 after a
  10-epoch warmup, start validation enabled for the patience reference (it is
  not a best.pt candidate), max grad norm 0.5, fp16 AMP.
- Final evaluation: the existing constrained beam evaluation on validation and
  test with 20 beams and k ∈ {5, 10, 20}. Test metrics never select a
  checkpoint. Comet is disabled.
- Every run starts from the same dataset-specific exp2 SFT-finetuned TIGER
  checkpoint. A run is never initialized from another grid point.

The fixed protocol is in `base_config.json`. The Danil-compatible reward
protocol is recorded as `task01.reward_protocol = danil_sigmoid_log_composition`;
the effective values are in `method.reward` (`composition`, `power`, component
`transform`/`normalization`) and its weight references. Validation NDCG is used
for checkpoint selection and early stopping. The start checkpoint's validation
seeds patience only and is not a best.pt candidate; only trained epochs are
eligible. Only the best trained model is written (`best.pt`); final metrics are
evaluated after reloading that checkpoint. The grid is defined in `sweep.json`.
`run.py` resolves one complete configuration in memory and stores it in the
run's `input_config.json` and `resolved_config.json`.

## Files

| File | Purpose |
| --- | --- |
| `base_config.json` | One complete fixed run configuration (v2 envelope). |
| `sweep.json` | Fixed overrides and path-based grid; the only file to edit for a new grid. |
| `config_engine.py` | Generic deep-merge, dotted-path, interpolation, grid, and run-ID engine. |
| `run.py` | Resolves one index; modes: info, count, list, preflight, validate, train, probe. |
| `submit.py` | Reads grid count/series and submits `sbatch --array=...` for the static SLURM file. |
| `preflight_all.sh` | Runs file preflight for all sweep entries; exits non-zero if any asset is missing. |
| `run_smoke.slurm` | Runs one GPU-backed preflight and model/data validation before an array submission. |
| `run_array.slurm` | Static array job body; one element per sweep entry. |
| `plot_probe.py` | Adds linear/log probability histograms to one-prefix probe outputs. |
| `aggregate_results.py` | Reads the locked grid snapshot and per-run records into one CSV. |
| `tests/test_config_engine.py` | Lightweight tests for merge/interpolation/grid/active-weight invariants. |

## Status and preflight

The grid uses Beauty; it uses the Beauty SFT-finetuned TIGER and initial
SASRec checkpoints.

Run this before submitting anything:

```bash
cd artifacts/exp1-weighted-rewards
./preflight_all.sh
```

Inspect the grid that `base_config` + `sweep` produce:

```bash
python run.py --mode count     # number of array entries
python run.py --mode list      # run IDs and mapped columns
python run.py --mode info      # series name and count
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
mkdir -p artifacts/exp1-weighted-rewards/logs
sbatch artifacts/exp1-weighted-rewards/run_smoke.slurm
# Use another sweep row, for example the first multiply configuration at index 7:
sbatch --export=ALL,SMOKE_INDEX=7 artifacts/exp1-weighted-rewards/run_smoke.slurm
```

The smoke job requests one GPU, loads the selected datamodule and checkpoints,
and exits before reward-cache construction or training.

## One run

From `artifacts/exp1-weighted-rewards` with the project environment active:

```bash
python run.py --index 2 --mode train --device cuda --tag local-test
```

`run.py` writes to `runs/<series_name>/<run_id>/<tag>/`. The tag must be unique; an existing
directory is rejected rather than overwritten. `--mode train` builds the
per-run reward cache, calibrates the GFlow weight once at the start checkpoint,
fine-tunes while saving the best validation checkpoint, reloads that checkpoint,
and writes validation/test beam-20 metrics from it. A full run can take a long
time; do not split it into segments.

Before training starts, `run.py` runs the same init-NLL and SASRec-teacher
sanity guards as the matched exp4 protocol and records them in
`resolved_config.json`. A mismatch raises instead of fine-tuning noise.

## Array launch

`run_array.slurm` is a static job body: it carries no array bounds and no
series-specific log path. Submit it through `submit.py`, which reads the
expanded grid and supplies both:

```bash
python submit.py --dry-run          # show the sbatch command
python submit.py                    # submit all rows
python submit.py --concurrency 2    # use SLURM %2 concurrency
```

`submit.py` derives `count` and `series_name` from `base_config` + `sweep`,
creates `logs/<series_name>/`, and calls:

```bash
sbatch --array=0-<count-1> \
  --output=logs/<series_name>/%A_%a.out \
  --error=logs/<series_name>/%A_%a.err \
  run_array.slurm
```

Changing only `sweep.json` changes the grid; the SLURM file and helper stay
unchanged. Direct `sbatch` is possible, but then supply `--array` and output
paths yourself. The launcher runs preflight before training, creates a unique
tag from job/array IDs, resolves paths relative to its own directory, and
propagates a non-zero Python exit code. SLURM logs are
`logs/<series_name>/<job>_<array>.out` and `.err`.

`run_array.slurm` as checked in requests one GPU, 8 CPUs, and 3 hours, and does
not request memory; override resources only if your cluster requires it. The
job body contains no `sbatch` call; the user controls submissions and
resources. The agent does not submit jobs.

## Full-catalog fixed-history probe

`run.py --mode probe --index <i>` runs the existing
`scripts/gflow_full_catalog_one_prefix_probe.py` for the first training example
(`task01.probe.example_index = 0`) with the run's actual mixed reward:
1000 steps, evaluation every 100 steps, score/train chunks of 32, and the
selected DB objective, using the start checkpoint. PrefixCE is not supported by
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
    --tag probe-from-cache --cache-path runs/<series_name>/<run_id>/<probe-tag>/reward_cache
```

The probe is a standalone one-example fitting diagnostic, not an evaluation of
the multi-user fine-tuned model. To probe a fine-tuned checkpoint, invoke
`scripts/gflow_full_catalog_one_prefix_probe.py` directly with the checkpoint
path and the same reward cache.

## Results and aggregation

Each training run writes:

- `input_config.json` — resolved absolute-path input config.
- `provenance.json` — git commit, SHA-256 of input assets/config/scripts, and GPU.
- `baseline_metrics.json` — start SFT-finetuned TIGER and frozen SASRec validation/test metrics.
- `calibration.json` — the chosen GFlow weight and gradient statistics.
- `resolved_config.json` — config, trainer, GFlow, calibration, sanity checks, and baselines.
- `training_history.json` — per-epoch history.
- `checkpoints/best.pt` — best validation checkpoint; `last.pt` is not written.
- `final_metrics.json` — selected TIGER validation/test HR, NDCG, Coverage, ARP at k=5/10/20, plus the start SFT-finetuned TIGER and SASRec baselines.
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

Do not regenerate the base config or grid from another script. Edit the
data files directly: fixed base values in `base_config.json`, fixed overrides
and grid axes in `sweep.json`. Check the expanded grid with
`python run.py --mode list` and lock a new series by running validation/training
(or a probe) with its new `series_name`.

Record hashes of the package before copying it to the cluster:

```bash
find . -type f -not -path './runs/*' -not -path './logs/*' \
  -not -path '*/__pycache__/*' -not -path './.pytest_cache/*' \
  -not -name 'SHA256SUMS' -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS
```

The run-level `provenance.json` records the git commit and hashes of the
actual copied scripts and inputs for each launch, plus base/sweep/config
hashes. Generated `runs/` and `logs/` directories are ignored by git; the
package definitions can be versioned.
