"""Exercise the actual streaming window up to 240s with compact token IDs."""
import pytest
import torch

from utils.dropout_forcing import InferenceHistory, sample_history_kv, update_window, window_positions


def new_cache(size):
    return dict(k=torch.zeros(1, size, 1, 1), v=torch.zeros(1, size, 1, 1),
                global_end_index=torch.zeros(1, dtype=torch.long),
                local_end_index=torch.zeros(1, dtype=torch.long))


def test_full_length_window_and_five_writes_per_block():
    history = InferenceHistory(0.5, 3, 12, 21, torch.Generator().manual_seed(4))
    cache = new_cache(12)
    for first in range(0, 963, 3):
        end = first + 3
        ids = torch.arange(first, end).float().reshape(1, 3, 1, 1)
        expected = list(range(3)) + list(range(max(3, end - 9), end))
        positions = window_positions(end, history, "cpu")
        last = min(end, 21)
        assert positions.tolist() == list(range(3)) + list(range(max(3, last - 9), last))
        for step in range(5):
            # Each denoise call can change the tail. Only the last one is clean.
            current = ids + 1000 * (4 - step)
            k, v = update_window(cache, first, current, -current, 1, history)
            assert k.flatten().tolist() == expected[:-3] + current.flatten().tolist()
            assert torch.equal(v, -k)
            assert cache["global_end_index"].item() == end
            assert cache["local_end_index"].item() == len(expected)
            before = k.clone()
            sample_history_kv(k, v, 3, 3, history)
            assert torch.equal(before, k)
    assert cache["k"].flatten().tolist() == [0, 1, 2] + list(range(954, 963))


def test_active_lengths_and_warmup():
    history = InferenceHistory(0.5, 3, 12, 21)
    cache = new_cache(12 * 1560)
    block = torch.randn(1, 4680, 1, 1)
    for i, length in enumerate([4680, 9360, 11700, 14040, 14040]):
        keys, values = update_window(cache, i * 4680, block, block, 1560, history)
        k, v = sample_history_kv(keys, values, 4680, 4680, history)
        assert k.size(1) == v.size(1) == length
        assert cache["k"].size(1) == 18720


def test_reject_invalid_geometry_or_skipped_blocks():
    block = torch.zeros(1, 3, 1, 1)
    cache = new_cache(12)
    history = InferenceHistory(0.5, 3, 12, 21)
    with pytest.raises(ValueError):
        update_window(cache, 6, block, block, 1, history)
    with pytest.raises(ValueError):
        update_window(cache, 0, block, block, 1, history._replace(train_frames=11))
