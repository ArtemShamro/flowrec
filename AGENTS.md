# FlowRec Research Fork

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
- Validate algorithmic changes with synthetic tests and smoke runs. Request approval before full training runs.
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
- `agent_docs/plan.md` — implementation roadmap and current progress.