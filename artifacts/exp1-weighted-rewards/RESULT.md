# Standard requirements for experiment result notebooks

This document defines the common structure of `results.ipynb` notebooks for
experiments under `artifacts/`. The goal is to make result reports comparable
across sweeps, datasets, objectives, reward definitions, and random seeds.

The notebook is an analysis artifact only. It must read saved run artifacts and
must not retrain models, select a checkpoint, overwrite result files, or change
the experiment configuration.

## Location and input data

Each experiment series must have one report notebook at:

```text
artifacts/<experiment>/runs/<series_name>/results.ipynb
```

The notebook must read:

- `grid_<series_name>.json` as the locked derived grid (`rows` with `index`,
  `run_id`, and mapped `columns`);
- `sweep_<series_name>.json` for the sweep declaration and its `columns`
  mapping when labels are needed;
- each completed run's `result.json`;
- `baseline_metrics.json` or the equivalent baseline record embedded in
  `result.json`;
- `resolved_config.json` when configuration details are needed for labels or
  protocol checks.

The notebook must discover runs from the selected `series_name`, not from all
directories under `runs/`. It must not rely on absolute paths from the machine
that produced the results.

The report must work with a partially transferred or partially completed
sweep. Missing runs are omitted from metric plots and reported explicitly;
they must never be silently interpreted as zero-valued metrics.

## Required configuration and completeness checks

The first code section must define the baseline switches:

```python
TIGER = True
SASREC = True
```

The loading section must:

1. read `series_name` and the locked `grid_<series_name>.json` rows;
2. count the expected number of grid points from those rows;
3. count completed, incomplete, failed, and skipped runs;
4. validate that every loaded run belongs to the requested dataset and series;
5. validate the run ID against the grid snapshot and its `run_id_template`/
   mapped `columns` (the concrete column names are data, not hardcoded in the
   report);
6. print or display the list of missing run IDs when the sweep is incomplete.

The report must state the aggregation unit. For multi-seed experiments, all
plots and headline tables must use the mean over seeds for the same
configuration. The number of seeds and the standard deviation must be retained
in the tables. A single-seed result is valid, but the table must show
`n_seeds = 1` rather than implying statistical replication.

## Required tables

### 1. Sweep and data coverage

Display a compact coverage table containing at least:

| Field | Requirement |
| --- | --- |
| Series | `series_name` |
| Dataset(s) | Dataset represented by the notebook |
| Expected runs | Number of rows in the locked grid snapshot |
| Completed runs | Number of usable `result.json` files |
| Incomplete/failed runs | Count and, if non-zero, run IDs |
| Seeds | Sorted list of observed seeds |
| Objectives | Sorted list of observed objectives |

### 2. Aggregated experiment metrics

Display one row per unique experiment configuration. The grouping keys must
include every parameter that can change the model or reward, for example:

- dataset;
- objective/loss;
- reward function or composition;
- reward power;
- SASRec/relevance weight;
- novelty weight;
- sampler or number of negatives when those vary;
- any other sweep parameter.

The table must include:

- `NDCG@10` mean and standard deviation;
- `Coverage@10` mean and standard deviation;
- `ARP@10` mean and standard deviation;
- `n_seeds`;
- the number of completed runs used for the row.

If the experiment reports other primary cutoffs, include the same metrics at
those cutoffs in a separate table or a clearly documented extension. Do not
silently replace `NDCG@10` or `Coverage@10` with another cutoff.

### 3. Baseline table

Display the initial TIGER checkpoint and SASRec teacher in one table with
rows for `validation` and `test`. At minimum include:

- `NDCG@10`;
- `Coverage@10`;
- `ARP@10`;
- the dataset;
- checkpoint/model identity;
- evaluation split.

The table must use the baseline metrics saved by the experiment protocol. It
must not recompute or estimate baselines from fine-tuned runs. If baselines are
missing or inconsistent across runs, the notebook must show a warning and
identify the affected runs.

### 4. Best configurations

Display a small table of the best configurations by `objective` and, when
relevant, by reward function and reward power. The selection criterion must be
stated explicitly. The default is maximum test `NDCG@10` for descriptive
analysis only; it must not be presented as a training checkpoint-selection
decision.

The table must retain the corresponding `Coverage@10`, `ARP@10`, reward
weights, function, power, objective, and `n_seeds`, so that a high-NDCG point
cannot be reported without its diversity trade-off.

## Required graphs

Each logical graph must be rendered by its own notebook code cell. A loop may
be used for data preparation, but it must not hide several report figures in a
single opaque cell. Every graph must have a title, axis labels, legend, and
consistent units.

### 1. NDCG@10 versus Coverage@10

This is the primary trade-off plot. Create one figure per objective/loss when
more than one objective is present.

Requirements:

- x-axis: `Coverage@10`;
- y-axis: `NDCG@10`;
- one point per aggregated configuration;
- reward weights annotated as `relevance/novelty` or an equally explicit form;
- reward function encoded by color or line style;
- reward power encoded by marker shape or another unambiguous visual channel;
- initial TIGER and SASRec shown as distinct reference markers when enabled;
- no mixing of validation and test points in the same figure;
- the plotted split must appear in the title or subtitle.

### 2. NDCG@10 versus novelty-related metric

Create one figure per objective/loss if a valid item-level `Novelty@10` metric
exists in the saved results. If it does not exist, do not rename another metric
to novelty. Instead, plot `NDCG@10` versus `ARP@10` and label it exactly as
`ARP@10`, with a short note explaining that ARP is only a popularity-related
proxy and is not `Novelty@10`.

Use the same encoding and baseline rules as in the Coverage plot. For ARP,
state whether lower or higher values represent the desired direction.

### 3. Metric response to reward weights

For each objective/loss, include a line or point plot showing how at least
`NDCG@10` and `Coverage@10` change as the relevance/SASRec weight changes.
Use separate style groups for reward function and reward power. The plot must
not connect points from different powers or reward functions as though they
formed one continuous sweep.

### 4. Optional diagnostics

The following are recommended when the experiment varies the corresponding
parameter:

- validation versus test NDCG@10 for checkpoint/generalization diagnostics;
- reward-distribution plots for the actual saved reward components and their
  composition;
- heatmaps over reward weight and reward power;
- per-seed error bars or scatter points before seed averaging;
- training curves such as validation NDCG and reward mean, clearly separated
  from final test metrics.

Optional plots must not replace the three required report views above.

## Baseline and evaluation rules

The notebook must follow `agent_docs/experiment_protocol.md`:

- initial TIGER and SASRec must be evaluated on both validation and test;
- final fine-tuned metrics must correspond to the reloaded selected
  `best.pt` checkpoint;
- test metrics are for reporting only and must not be used to claim checkpoint
  selection or hyperparameter tuning;
- validation and test results must be kept in separate tables and figures;
- the notebook must display the checkpoint-selection monitor and direction if
  that information is available in the saved configuration.

## Presentation and reproducibility

Use the same metric names as the result files, including capitalization such as
`NDCG@10`, `Coverage@10`, and `ARP@10`. Never silently relabel a metric.

Every figure must be reproducible from the files in the selected series
directory. Do not hard-code metric values, run IDs, baseline coordinates, or
the number of completed runs. Hard-coded color palettes and marker mappings are
allowed when they are documented and consistent across notebooks.

The notebook should finish with a short textual summary containing:

- how many runs were loaded;
- which objectives and reward configurations are represented;
- whether the sweep is complete;
- the main observed NDCG/Coverage trade-off;
- any missing metrics, missing baselines, or unresolved data-quality issues.

Generated notebooks and local result files remain experiment artifacts. They
must not modify the shared library, training configuration, or saved run
records while being executed.
