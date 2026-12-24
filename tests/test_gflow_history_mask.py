"""History masking in exact flows and the policy's valid-action softmax."""

import pytest
import torch

from flowrec.ft_methods.gflow.exact_flows import CatalogPrefixFlowIndex


def _index_and_history():
    catalog = torch.tensor([[0, 0], [0, 1], [1, 0]])
    rewards = torch.tensor([[1.0, 3.0, 2.0]])
    history = torch.tensor([[True, False, False]])  # item 0 is observed
    return catalog, rewards, history, CatalogPrefixFlowIndex(catalog)


def test_child_flows_remove_history_items_and_branches():
    catalog, rewards, history, index = _index_and_history()
    logs, valid = index.child_log_flows(
        catalog.unsqueeze(0), rewards, history_mask=history,
    )

    # Depth 0: child 0 still contains item 1 (reward 3), child 1 is item 2
    # (reward 2).  Depth 1: under prefix 0 the history leaf (item 0) is
    # invalid while item 1 survives; under prefix 1 only item 2 is valid.
    torch.testing.assert_close(
        logs.exp(),
        torch.tensor([[
            [[3.0, 2.0], [0.0, 3.0]],
            [[3.0, 2.0], [0.0, 3.0]],
            [[3.0, 2.0], [2.0, 0.0]],
        ]]),
    )
    assert valid.tolist() == [[
        [[True, True], [False, True]],
        [[True, True], [False, True]],
        [[True, True], [True, False]],
    ]]


def test_prefix_flows_renormalize_the_root_over_eligible_items():
    catalog, rewards, history, index = _index_and_history()
    paths = catalog[[1, 2]].unsqueeze(0)  # eligible items only
    flows = index.prefix_log_flows(
        paths, rewards, reward_epsilon=1e-6, history_mask=history,
    )
    # Root = item 1 + item 2 = 5 (item 0 removed); branches/leaves follow.
    torch.testing.assert_close(
        flows.exp(),
        torch.tensor([[[5.0, 3.0, 3.0], [5.0, 2.0, 2.0]]]),
    )


def test_history_mask_blocks_a_branch_whose_whole_subtree_is_history():
    catalog, rewards, _, index = _index_and_history()
    history = torch.tensor([[True, True, False]])  # items 0 and 1 observed
    logs, valid = index.child_log_flows(
        catalog.unsqueeze(0), rewards, history_mask=history,
    )
    # Both items under first-token branch 0 are history, so the branch is
    # invalid at depth 0; only item 2 (first token 1) remains eligible.
    assert valid[0, 0, 0].tolist() == [False, True]
    torch.testing.assert_close(logs[0, 0, 0].exp(), torch.tensor([0.0, 2.0]))
    assert valid[0, 0, 1].tolist() == [False, False]
    assert valid[0, 2, 1].tolist() == [True, False]


def test_history_mask_requires_the_catalog_width():
    catalog, rewards, history, index = _index_and_history()
    with pytest.raises(ValueError, match="catalog has"):
        index.child_log_flows(
            catalog.unsqueeze(0), rewards,
            history_mask=torch.ones(1, 2, dtype=torch.bool),
        )


def test_no_history_keeps_structural_validity():
    catalog, rewards, _, index = _index_and_history()
    logs, valid = index.child_log_flows(catalog.unsqueeze(0), rewards)
    # Item 0 is a legal action when no history mask is supplied.
    assert valid[0, 0, 1, 0].item() is True
    torch.testing.assert_close(logs[0, 0, 1].exp(), torch.tensor([1.0, 3.0]))
