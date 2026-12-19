import pytest
import torch

from flowrec.rewards.novelty import NoveltyRewardConfig, NoveltyRewardModel
from flowrec.trajectories.semantic import SemanticTrajectoryBatch


def _trajectories(candidate_ids: torch.Tensor) -> SemanticTrajectoryBatch:
    candidate_ids = candidate_ids.long()
    tokens = torch.zeros((*candidate_ids.shape, 2), dtype=torch.long)
    return SemanticTrajectoryBatch(
        candidate_token_ids=tokens,
        candidate_token_mask=torch.ones_like(tokens, dtype=torch.bool),
        is_positive=torch.zeros_like(candidate_ids, dtype=torch.bool),
        extra={"candidate_item_ids": candidate_ids},
    )


def test_novelty_uses_smoothed_train_counts_and_minmax_normalization():
    model = NoveltyRewardModel(
        {"a": 3, "b": 1},
        {"a": 1, "b": 2, "c": 3},
        4,
    )

    # p~=([3+1], [1+1], [0+1]) / (4 + 1*3) = (4, 2, 1) / 7.
    rewards = model({}, _trajectories(torch.tensor([[1, 2, 3]])))
    # The mathematical min-max minimum is 0; the model applies the GFlow
    # epsilon floor so log(reward) remains finite.
    assert rewards[0, 0].item() == pytest.approx(model.cfg.reward_epsilon)
    assert rewards[0, 1].item() > rewards[0, 0].item()
    assert rewards[0, 2].item() == pytest.approx(1.0, abs=1e-6)
    assert model.num_training_interactions == 4
    assert model.num_catalog_items == 3


def test_novelty_maps_semantic_rows_and_masks_invalid_candidates():
    model = NoveltyRewardModel(
        {"a": 1, "b": 1},
        {"a": 1, "b": 2},
        3,
        item_id_by_semantic_row=torch.tensor([2, 1]),
    )
    traj = SemanticTrajectoryBatch(
        torch.zeros((1, 2, 2), dtype=torch.long),
        torch.ones((1, 2, 2), dtype=torch.bool),
        torch.zeros((1, 2), dtype=torch.bool),
        candidate_item_row_ids=torch.tensor([[0, 4]]),
    )
    rewards = model({}, traj)
    assert rewards.shape == (1, 2)
    assert rewards[0, 1].item() == pytest.approx(model.cfg.reward_epsilon)


def test_novelty_rejects_zero_delta_with_unseen_items():
    with pytest.raises(ValueError, match="strictly positive"):
        NoveltyRewardModel(
            {"a": 1}, {"a": 1, "b": 2}, 3, NoveltyRewardConfig(delta=0)
        )
