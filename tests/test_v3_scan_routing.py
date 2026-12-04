"""Regression tests for v3 confident and legal topology routing."""
import math

import pytest
import torch

from basicsr.archs.modules.translation_consistent_scan import (
    TranslationConsistentASSM)


def _scan(block_size=4):
    return TranslationConsistentASSM(
        dim=8, d_state=4, input_resolution=(8, 8), num_tokens=8,
        inner_rank=4, mlp_ratio=1.0, block_size=block_size,
        prompt_scale=0.1, bidirectional=False)


def test_topology_route_is_deterministic_and_straight_through():
    module = _scan().train()
    logits = torch.randn(2, 4, 5, requires_grad=True)
    hard_a, soft_a = module._topology_route(logits)
    hard_b, soft_b = module._topology_route(logits)
    assert torch.equal(hard_a, hard_b)
    assert torch.equal(soft_a, soft_b)
    assert torch.allclose(hard_a.detach().sum(-1), torch.ones(2, 4))
    (hard_a * torch.arange(5, dtype=hard_a.dtype)).sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_mutual_information_objective_has_confidence_gradient():
    module = _scan()
    logits_a = (1e-3 * torch.randn(2, 2, 2, 5)).requires_grad_()
    logits_b = (1e-3 * torch.randn(2, 2, 2, 5)).requires_grad_()
    probability_a = logits_a.softmax(-1)
    probability_b = logits_b.softmax(-1)
    (_, balance, conditional_entropy, mutual_information, confidence,
     marginal) = module._route_objectives(probability_a, probability_b)
    assert conditional_entropy.item() == pytest.approx(math.log(5), abs=1e-4)
    assert balance.item() >= -1e-6
    assert confidence.item() == pytest.approx(0.8, abs=1e-3)
    assert torch.allclose(marginal.sum(), torch.ones(()), atol=1e-6)
    mutual_information.backward()
    assert logits_a.grad.abs().sum() > 0
    assert logits_b.grad.abs().sum() > 0


def test_rank_is_a_true_permutation_for_mixed_routes():
    module = _scan(block_size=4)
    route_ids = torch.tensor([[0, 1, 2, 3], [4, 3, 2, 1]])
    rank = module._rank(route_ids, height=8, width=8)
    expected = torch.arange(64).expand(2, -1)
    assert torch.equal(rank.sort(dim=1).values, expected)


def test_temperature_validation_and_eval_determinism():
    module = _scan().eval()
    module.set_topology_temperature(0.3)
    assert module.topology_temperature == pytest.approx(0.3)
    logits = torch.randn(2, 4, 5)
    route_a = module._topology_route(logits)
    route_b = module._topology_route(logits)
    assert all(torch.equal(a, b) for a, b in zip(route_a, route_b))
    for invalid in (0, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError):
            module.set_topology_temperature(invalid)
