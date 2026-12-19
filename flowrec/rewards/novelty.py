"""Training-catalog novelty reward based on smoothed item frequencies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import math
import torch
import torch.nn as nn

from flowrec.models.base import Batch
from flowrec.trajectories.semantic import SemanticTrajectoryBatch


@dataclass(frozen=True, slots=True)
class NoveltyRewardConfig:
    """Configuration for the catalog-level novelty reward.

    Counts must come from the training split.  With the default ``delta=1``
    every catalog item receives one pseudo-count before self-information is
    computed, so items absent from training remain finite and valid.
    """

    delta: float = 1.0
    reward_epsilon: float = 1e-6
    normalization: Literal["minmax"] = "minmax"
    target_item_key: str = "target_item_ids"
    allow_invalid_candidates: bool = True


class NoveltyRewardModel(nn.Module):
    """Pointwise novelty reward over the fixed training item catalog.

    ``__init__`` computes the smoothed probabilities and min-max normalized
    self-information once.  ``forward`` only resolves candidate IDs and does a
    tensor lookup, so reward evaluation does not revisit the interaction frame
    or recompute catalog statistics.
    """

    def __init__(
        self,
        item_counts_by_raw_id: Mapping[str, int],
        item2id: Mapping[str, int],
        item_vocab_size: int,
        cfg: NoveltyRewardConfig | None = None,
        *,
        item_id_by_semantic_row: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or NoveltyRewardConfig()
        delta = float(self.cfg.delta)
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError(
                f"delta must be finite and strictly positive for finite novelty rewards, got {delta!r}"
            )
        if self.cfg.normalization != "minmax":
            raise ValueError(f"Unknown novelty normalization: {self.cfg.normalization!r}")

        vocab_size = int(item_vocab_size)
        if vocab_size < 1:
            raise ValueError("item_vocab_size must be positive")
        counts = torch.zeros(vocab_size, dtype=torch.float64)
        for raw_item, count in item_counts_by_raw_id.items():
            item_id = item2id.get(str(raw_item))
            if item_id is None:
                continue
            item_id = int(item_id)
            if 0 < item_id < vocab_size:
                value = int(count)
                if value < 0:
                    raise ValueError(f"item count must be non-negative, got {value} for {raw_item!r}")
                counts[item_id] = value

        num_items = vocab_size - 1  # ID 0 is padding, not a catalog item.
        total = counts[1:].sum()
        denominator = total + delta * num_items
        if denominator <= 0:
            raise ValueError(
                "Novelty statistics have zero probability mass; provide a non-empty catalog or delta > 0"
            )
        probabilities = (counts + delta) / denominator
        self_information = -torch.log(probabilities[1:])
        q_min = self_information.min()
        q_max = self_information.max()
        span = q_max - q_min
        if span > 0:
            rewards = (self_information - q_min) / span
        else:
            # A uniform catalog has no relative novelty ordering.  Keep it
            # neutral and strictly positive instead of producing NaNs.
            rewards = torch.ones_like(self_information)

        values = torch.full((vocab_size,), float(self.cfg.reward_epsilon), dtype=torch.float32)
        values[1:] = rewards.to(dtype=values.dtype).clamp_min(float(self.cfg.reward_epsilon))
        self.register_buffer("item_rewards", values, persistent=True)
        self.register_buffer("item_counts", counts.to(dtype=torch.long), persistent=True)
        self.register_buffer("item_id_by_semantic_row", (
            item_id_by_semantic_row.long()
            if item_id_by_semantic_row is not None
            else torch.empty(0, dtype=torch.long)
        ), persistent=True)
        self.num_training_interactions = int(total.item())
        self.num_catalog_items = num_items

    def forward(self, batch: Batch, trajectories: SemanticTrajectoryBatch) -> torch.Tensor:
        candidate_item_ids = self.resolve_candidate_item_ids(batch, trajectories)
        invalid = candidate_item_ids.lt(0) | candidate_item_ids.ge(self.item_rewards.numel())
        if invalid.any() and not self.cfg.allow_invalid_candidates:
            raise ValueError("Some novelty reward candidates could not be mapped to catalog item IDs")
        safe_ids = candidate_item_ids.clamp_min(0).clamp_max(self.item_rewards.numel() - 1)
        rewards = self.item_rewards.to(safe_ids.device)[safe_ids]
        return rewards.masked_fill(invalid, float(self.cfg.reward_epsilon)).clamp_min(
            float(self.cfg.reward_epsilon)
        ).detach()

    def resolve_candidate_item_ids(
        self, batch: Batch, trajectories: SemanticTrajectoryBatch
    ) -> torch.Tensor:
        device = trajectories.candidate_token_ids.device
        bsz, n_candidates = trajectories.batch_size, trajectories.num_candidates
        from_extra = trajectories.extra.get("candidate_item_ids")
        if torch.is_tensor(from_extra):
            candidate_item_ids = from_extra.to(device).long()
        elif trajectories.candidate_item_row_ids is not None:
            candidate_item_ids = trajectories.candidate_item_row_ids.to(device).long()
            mapping = self.item_id_by_semantic_row.to(device)
            if mapping.numel() > 0:
                valid_rows = (candidate_item_ids >= 0) & (candidate_item_ids < mapping.numel())
                safe_rows = candidate_item_ids.clamp_min(0).clamp_max(mapping.numel() - 1)
                mapped = mapping[safe_rows]
                candidate_item_ids = torch.where(valid_rows, mapped, torch.full_like(mapped, -1))
        else:
            candidate_item_ids = torch.full((bsz, n_candidates), -1, device=device, dtype=torch.long)
        if candidate_item_ids.shape != (bsz, n_candidates):
            raise ValueError(
                "candidate_item_ids must have shape "
                f"{(bsz, n_candidates)}, got {tuple(candidate_item_ids.shape)}"
            )
        target_ids = batch.get(self.cfg.target_item_key)
        if target_ids is not None:
            target_ids = target_ids.to(device).long().reshape(bsz, 1)
            candidate_item_ids = torch.where(
                trajectories.is_positive.to(device).bool(),
                target_ids.expand_as(candidate_item_ids),
                candidate_item_ids,
            )
        return candidate_item_ids
