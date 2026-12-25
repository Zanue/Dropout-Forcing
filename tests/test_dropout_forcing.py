"""Training and inference operators on CPU, with no Wan weights."""
import pytest
import torch

from utils.dropout_forcing import (
    InferenceHistory, TrainingHistory, sample_history_kv, sample_step_masks,
    training_kv,
)


def make_cache(shape, dtype=torch.float32):
    return {name: torch.zeros(shape, dtype=dtype) for name in ("k", "v")} | {
        name: torch.zeros(1, dtype=torch.long) for name in ("global_end_index", "local_end_index")
    }


def test_paper_two_token_example():
    # Appendix A.1: identical logits, history value 1 and current value 0.
    cache = make_cache((1, 2, 1, 1))
    cache["v"][:, 0] = 1
    current = torch.zeros(1, 1, 1, 1)
    results = []
    for bit in (False, True):
        step = TrainingHistory(torch.tensor([[bit]]), 0.5, False)
        key, value = training_kv(cache, 1, current, current, step)
        assert key.size(1) == 2
        results.append((key.softmax(1) * value).sum().item())
    assert results == [0.0, 1.0]
    assert cache["v"][0, 0].item() == 1.0


def test_mask_scope_and_scaling():
    torch.manual_seed(125)
    masks = sample_step_masks(4, 2, 128, 0.5, "cpu")
    assert masks.shape == (4, 2, 128) and masks.dtype == torch.bool
    assert not torch.equal(masks[0], masks[1])
    assert not torch.equal(masks[:, 0], masks[:, 1])
    cache = make_cache((2, 128, 4, 8), torch.bfloat16)
    cache["v"].fill_(1)
    cache["k"].normal_()
    step = TrainingHistory(masks[2], 0.5, False)
    current = torch.randn(2, 8, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    before = {name: tensor.clone() for name, tensor in cache.items()}
    for start in (0, 32, 72):
        k, v = training_kv(cache, start, current, current, step)
        assert v.dtype == k.dtype == torch.bfloat16
        expected = masks[2, :, :start, None, None].to(v.dtype) * 2
        torch.testing.assert_close(v[:, :start], expected.expand_as(v[:, :start]))
        assert torch.equal(k[:, :start], cache["k"][:, :start])
        assert torch.equal(v[:, start:], current)
    (v.float() + k.float()).sum().backward()
    assert torch.all(current.grad == 2)
    for name, tensor in before.items():
        assert torch.equal(cache[name], tensor)


def test_disabled_operations_skip_random_draws():
    state = torch.random.get_rng_state()
    assert sample_step_masks(4, 1, 5, 0.0, "cpu") is None
    key = torch.ones(1, 12, 2, 8)
    full = InferenceHistory(1.0, 3, 12, 21)
    assert sample_history_kv(key, key, 3, 3, full)[0] is key
    assert sample_history_kv(key, key, 9, 3, full._replace(keep_ratio=0.5))[0] is key
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("rate", [-0.1, 1.0, 1.2, float("nan")])
def test_invalid_rates(rate):
    with pytest.raises(ValueError):
        sample_step_masks(1, 1, 2, rate, "cpu")
    key = torch.zeros(1, 4, 1, 2)
    with pytest.raises(ValueError):
        sample_history_kv(key, key, 1, 1, InferenceHistory(1.0 - rate, 1, 4, 4))


def test_independent_per_head_without_replacement():
    rng = torch.Generator().manual_seed(5)
    config = InferenceHistory(0.5, 3, 12, 21, rng)
    keys = torch.arange(120).view(1, -1, 1, 1).expand(2, -1, 4, 3)
    values = keys * -7 + 3
    state = torch.random.get_rng_state()
    k, v = sample_history_kv(keys, values, 30, 30, config)
    assert k.shape == (2, 90, 4, 3)
    assert torch.equal(v, k * -7 + 3)
    assert torch.equal(k[:, :30], keys[:, :30])
    assert torch.equal(k[:, -30:], keys[:, -30:])
    middle = k[:, 30:-30, :, 0].transpose(1, 2).reshape(8, 30).sort().values
    assert middle.min() >= 30 and middle.max() < 90
    assert torch.all(middle.diff() > 0)
    assert middle.unique(dim=0).size(0) == 8
    assert not torch.equal(k, sample_history_kv(keys, values, 30, 30, config)[0])
    rng.manual_seed(5)
    assert torch.equal(k, sample_history_kv(keys, values, 30, 30, config)[0])
    assert torch.equal(state, torch.random.get_rng_state())
