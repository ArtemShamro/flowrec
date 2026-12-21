# FlowRec Research Fork

## General working instructions

- Communicate with the user in Russian; write code, comments, docstrings, and technical documentation in English.
- For substantial changes, propose an implementation plan before editing. Proceed directly for small changes.
- Explain non-trivial architectural decisions and trade-offs. Report changes, verification, and unresolved issues.
- Always ask for and receive explicit user confirmation before creating any commit. Commit only a completed, meaningful unit of work; do not automatically commit individual edits or unfinished task documents. Once approved, separate commits by logical task and keep them suitable for eventual upstream integration. Do not include unrelated user changes. Pushing is prohibited.
- Prefer maximum reuse of existing interfaces and components; use inheritance when justified.

## WHAT — Project overview

This is a Computer Science and Data Science research project focused on transformer-based generative recommender systems. The target architecture is TIGER, an autoregressive transformer model that generates item semantic IDs produced by an RQ-VAE tokenizer.

This repository is a research fork of FlowRec, a framework for studying Generative Flow Networks (GFlowNets) for fine-tuning generative recommender systems. See @README.md for the upstream project description.

GFlowNets learn a sequential generation policy that samples objects with probabilities proportional to their rewards, rather than only maximizing expected reward. In generative recommendation, these objects are items represented as sequences of semantic tokens, while reward functions encode desirable recommendation properties such as relevance, novelty, and popularity.

## WHY — Research objectives

Extend the existing GFlowNet fine-tuning framework to multiple, potentially conflicting reward objectives.

- Train a single model conditioned on a preference vector specifying relative reward priorities.
- Enable control over recommendation trade-offs at inference time without retraining the model.
- Investigate the attainable Pareto front and compare preference-conditioned generation against fixed-weight baselines.

The research builds on GFlowGR and Multi-Objective GFlowNets. Both papers are available in `agent_space/papers/`.

## HOW — Project-specific rules

- Preserve autoregressive semantic ID generation and the existing tokenizer.
- Preserve the original training and evaluation pipelines when multi-objective conditioning is disabled.
- Keep model predictions in `flowrec/models/` and training objectives in `flowrec/ft_methods/`. Keep experiment orchestration outside the core library.
- Specify changes to reward definitions, normalization, loss formulations, and sampling policies before implementing them.
- Record experiment configurations, seeds, dataset splits, checkpoint identifiers, and individual reward metrics.
- The agent works locally on a machine with an NVIDIA GeForce GTX 1050 Ti. Local synthetic smoke tests are allowed with explicit limits on steps and data volume; record those limits and results.
- Prepare and validate code, configurations, launch scripts, and instructions. Full experiments and all cluster submissions are performed by the user; do not launch them or invoke `sbatch`.
- Place new user-specific experiment configurations, Python entrypoints, SLURM scripts, outputs, and intermediate experiment data under `artifacts/`, rather than the shared `configs/` and `scripts/` directories. Reusable rewards, models, and training methods belong in the library.
- The user copies the experiment folder to the cluster manually. Record configuration and script versions or hashes alongside the code commit; ignored experiment files are not distributed through Git.
- Submit independent experiment runs as separate SLURM jobs or separate job-array elements. Do not split one training run into time segments.
- Store temporary scripts and debugging artifacts in `agent_space/`. Do not commit generated datasets, checkpoints, or temporary results.

## Repository structure

- `flowrec/models/` — TIGER, GPT-2, SASRec, and other model implementations.
- `flowrec/ft_methods/` — training objectives and fine-tuning methods.
- `flowrec/data/` — datasets, splits, and batches.
- `flowrec/{item_representation,rewards,candidates,trajectories}/` — tokenization, rewards, candidate selection, and trajectory construction.
- `flowrec/{training,evaluation,inference}/` — training, evaluation, and generation pipelines.
- `scripts/`, `configs/` — experiment runners and configurations. Consult experiment-specific README files for execution commands.
- `tests/` — pytest tests.
- `docs/`, `examples/` — references and notebooks.
- `datasets/`, `checkpoints/`, `results/` — research artifacts.

## Additional context

Consult only the documents relevant to the current task:

- `agent_docs/research.md` — mathematical formulation, hypotheses, and research questions.
- `agent_docs/architecture.md` — model interfaces and training/inference code paths.
- `agent_docs/experiments.md` — experiment protocols, execution commands, baselines, and metrics.
- `agent_docs/experiment_protocol.md` — required baseline, checkpoint-selection, and final validation/test evaluation order, including SASRec reference metrics.
- `agent_docs/code_style.md` — experiment implementation style, infrastructure reuse, and compatibility requirements for names and function signatures.
- `agent_docs/plan.md` — implementation roadmap and current progress.
