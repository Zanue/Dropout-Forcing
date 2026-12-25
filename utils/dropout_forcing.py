"""History operations for cached self-attention, independent of Wan and CUDA.

K and V have shape [batch, tokens, heads, head_dim]. Cache offsets are in
tokens. All window sizes and temporal RoPE positions are in latent frames.
"""

import math
from typing import NamedTuple, Optional

import torch


class TrainingHistory(NamedTuple):
    """Immutable inputs to one forward, also used during checkpoint replay."""

    mask: Optional[torch.Tensor]  # [batch, absolute token position]
    drop_rate: float
    refresh: bool


class InferenceHistory(NamedTuple):
    keep_ratio: float
    sink_frames: int
    window_frames: int
    train_frames: int
    generator: Optional[torch.Generator] = None


def sample_step_masks(num_steps, batch_size, num_tokens, drop_rate, device, generator=None):
    """Draw once per rollout. Later chunks reuse the same prefix at step s."""
    if not 0 <= drop_rate < 1:
        raise ValueError("train_dropout_rate must be in [0, 1)")
    if drop_rate == 0:
        return None
    return torch.rand(num_steps, batch_size, num_tokens, device=device, generator=generator) < (1 - drop_rate)


def training_kv(cache, start, key, value, history: TrainingHistory):
    """Read clean history and concatenate live, differentiable current K/V.

    Only refresh commits to the cache. In particular a checkpoint replay of an
    earlier denoising forward must not consult or change the latest write cursor.
    """
    end = start + key.size(1)
    if start < 0 or end > cache["k"].size(1):
        raise ValueError("Training block exceeds the full rollout cache")
    if history.refresh:
        with torch.no_grad():
            cache["k"][:, start:end].copy_(key)
            cache["v"][:, start:end].copy_(value)
            cache["global_end_index"].fill_(end)
            cache["local_end_index"].fill_(end)
    if start == 0:
        return key, value

    past_key = cache["k"][:, :start].detach()
    past_value = cache["v"][:, :start].detach()
    if history.drop_rate:
        # The mask is shared across heads and layers. Preserve the softmax
        # denominator and the value dtype. Never change the stored values.
        keep = history.mask[:, :start, None, None]
        scale = keep.to(dtype=past_value.dtype) / (1 - history.drop_rate)
        past_value = past_value * scale
    return torch.cat((past_key, key), dim=1), torch.cat((past_value, value), dim=1)


def window_positions(end, history: InferenceHistory, device):
    """SGF top-aligned temporal indices for a window ending at frame end-1."""
    occupied = min(end, history.window_frames)
    pinned = min(occupied, history.sink_frames)
    last = min(end, history.train_frames)
    positions = torch.arange(occupied, device=device)
    positions[pinned:] += last - occupied
    return positions


@torch.no_grad()
def update_window(cache, start, key, value, tokens_per_frame, history: InferenceHistory):
    """Append a new block or overwrite its slot during denoising/refresh.

    Keep raw keys so their temporal positions can change as the window moves.
    Only the arrival of a new block can evict any non-sink history.
    """
    length = key.size(1)
    capacity = history.window_frames * tokens_per_frame
    sink = history.sink_frames * tokens_per_frame
    if not (0 <= sink <= capacity - length and capacity <= history.train_frames * tokens_per_frame):
        raise ValueError("Expected sink + current block <= window <= training length")
    if cache["k"].size(1) != capacity or start % tokens_per_frame or length % tokens_per_frame:
        raise ValueError("Inconsistent streaming KV cache size or frame alignment")

    # A host-side token counter avoids synchronizing with the GPU at each layer.
    previous = cache.get("stream_end", 0)
    end = start + length
    if start == previous:
        evict = max(0, min(previous, capacity) + length - capacity)
        if evict:
            for name in ("k", "v"):
                buf = cache[name]
                buf[:, sink:capacity - evict].copy_(buf[:, sink + evict:].clone())
    elif end != previous:
        raise ValueError("Streaming KV blocks must be contiguous or repeat the current block")

    used = min(end, capacity)
    cache["k"][:, used - length:used].copy_(key)
    cache["v"][:, used - length:used].copy_(value)
    cache["stream_end"] = end
    cache["global_end_index"].fill_(end)
    cache["local_end_index"].fill_(used)
    return cache["k"][:, :used], cache["v"][:, :used]


def sample_history_kv(key, value, sink_tokens, current_tokens, history: InferenceHistory):
    """Gather the same K/V pairs per head, preserving the sink and current block.

    Sample a fixed number without replacement per (sample, head), so a single
    dense attention call can process every head with a shorter sequence.
    """
    if not 0 < history.keep_ratio <= 1:
        raise ValueError("inference_keep_ratio must be in (0, 1]")
    batch, length, heads, dim = key.shape
    stop = length - current_tokens
    eligible = stop - sink_tokens
    if eligible <= 0 or history.keep_ratio == 1:
        return key, value
    count = max(1, math.floor(eligible * history.keep_ratio))
    scores = torch.rand(batch, heads, eligible, device=key.device, generator=history.generator)
    selected = scores.topk(count, dim=-1, sorted=False).indices
    indices = selected.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, dim)

    def gather(x):
        middle = x[:, sink_tokens:stop].gather(1, indices)
        return torch.cat((x[:, :sink_tokens], middle, x[:, stop:]), dim=1)

    return gather(key), gather(value)
