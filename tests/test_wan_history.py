"""Exercise the real Wan blocks and checkpoint path using a tiny CPU model."""
import pytest
import torch
import torch.nn.functional as F

from utils.dropout_forcing import InferenceHistory, TrainingHistory, sample_step_masks
from wan.modules import causal_model, model


@pytest.fixture
def tiny_wan(monkeypatch):
    def cpu_attention(q, k, v, **kwargs):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    # Only replace the CUDA kernels. Keep projections, RoPE, attention inputs,
    # residuals, text conditioning and checkpoint replay in the real model.
    monkeypatch.setattr(model, "flash_attention", cpu_attention)
    monkeypatch.setattr(causal_model, "attention", cpu_attention)
    torch.manual_seed(17)
    net = causal_model.CausalWanModel(
        dim=24, num_heads=2, num_layers=2, ffn_dim=48, text_dim=8,
        text_len=4, freq_dim=8, in_dim=2, out_dim=2,
    ).eval()
    # Wan initializes the output layer to zero. Give the test a gradient.
    torch.nn.init.normal_(net.head.head.weight, std=0.1)
    return net


def run_chunks(net, num_chunks, mode, checkpoint=False):
    torch.manual_seed(28)
    batch = 2
    caches = []
    context_cache = []
    for _ in net.blocks:
        capacity = 12 if mode == "stream" else 21
        caches.append(dict(
            k=torch.zeros(batch, capacity * 4, 2, 12), v=torch.zeros(batch, capacity * 4, 2, 12),
            global_end_index=torch.zeros(1, dtype=torch.long), local_end_index=torch.zeros(1, dtype=torch.long),
        ))
        context_cache.append(dict(is_init=False))
    text = torch.randn(batch, 4, 8)
    masks = sample_step_masks(4, batch, 21 * 4, 0.5, "cpu")
    noise = torch.randn(num_chunks, batch, 2, 3, 4, 4)
    net.gradient_checkpointing = checkpoint
    outputs = []
    for i, block in enumerate(noise):
        step = i % 4
        args = dict(context=text, seq_len=12, current_start=i * 12, kv_cache=caches,
                    crossattn_cache=context_cache)
        if mode == "stream":
            args["history"] = InferenceHistory(1.0, 3, 12, 21)
        elif mode == "train":
            args["history"] = TrainingHistory(masks[step], 0.5, False)
        elif mode == "control":
            args["history"] = TrainingHistory(None, 0, False)
        result = net(block, t=torch.full((batch, 3), 750), **args)
        outputs.append(result)
        if mode in ("train", "control"):
            args["history"] = args["history"]._replace(refresh=True)
        with torch.no_grad():
            net(result.detach(), t=torch.zeros(batch, 3), **args)
    return torch.stack(outputs), caches


@torch.no_grad()
def test_training_and_streaming_match_before_eviction_without_dropout(tiny_wan):
    expected, _ = run_chunks(tiny_wan, 4, "control")
    outputs, _ = run_chunks(tiny_wan, 4, "stream")
    torch.testing.assert_close(outputs, expected)
    actual, _ = run_chunks(tiny_wan, 4, "train")
    torch.testing.assert_close(actual[:1], expected[:1])
    assert not torch.allclose(actual[1:], expected[1:])


def test_checkpoint_replay_is_read_only_and_preserves_gradients(tiny_wan):
    def run(checkpoint):
        tiny_wan.zero_grad(set_to_none=True)
        outputs, caches = run_chunks(tiny_wan, 4, "train", checkpoint)
        before = [{name: v.clone() for name, v in layer.items()} for layer in caches]
        outputs.square().mean().backward()
        for layer, original in zip(caches, before):
            for name, v in layer.items():
                assert not v.requires_grad and torch.equal(v, original[name])
        grads = {k: v.grad.clone() for k, v in tiny_wan.named_parameters() if v.grad is not None}
        for projection in ("self_attn.k", "self_attn.v", "cross_attn.v"):
            assert grads[f"blocks.0.{projection}.weight"].norm() > 0
        return outputs.detach(), grads

    reference, grads = run(False)
    actual, replay_grads = run(True)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(replay_grads, grads)


def test_frozen_temporal_geometry_preserves_spatial_coordinates(tiny_wan):
    history = InferenceHistory(0.5, 3, 12, 21)
    # At block 8, actual frame IDs [0..2, 15..23] map to [0..2, 12..20].
    phases = causal_model.window_rope_freqs(tiny_wan.freqs, (3, 2, 3), 21 * 6, history)
    keys = torch.randn(2, 12 * 6, 2, 12)
    actual = causal_model.apply_window_rope(keys, phases)
    reference = []
    for start, frames, values in ((0, 3, keys[:, :18]), (12, 9, keys[:, 18:])):
        grid = torch.tensor([[frames, 2, 3]] * 2)
        reference.append(causal_model.causal_rope_apply(values, grid, tiny_wan.freqs, start))
    torch.testing.assert_close(actual, torch.cat(reference, dim=1))
    torch.testing.assert_close(phases, causal_model.window_rope_freqs(
        tiny_wan.freqs, (3, 2, 3), 960 * 6, history))


@torch.no_grad()
def test_attention_reads_paired_tokens_at_sgf_positions_through_240s(tiny_wan, monkeypatch):
    """Inspect Q/K/V at the attention boundary, after RoPE and per-head selection."""
    history = InferenceHistory(0.5, 3, 12, 21, torch.Generator().manual_seed(29))
    layer = causal_model.CausalWanSelfAttention(24, 2, qk_norm=False)
    for name in ("q", "k", "v"):
        setattr(layer, name, torch.nn.Identity())
    grid = torch.tensor([[3, 2, 3]])
    block = 18  # Three frames, six spatial tokens per frame.
    cache = dict(k=torch.zeros(1, 72, 2, 12), v=torch.zeros(1, 72, 2, 12),
                 global_end_index=torch.zeros(1), local_end_index=torch.zeros(1))
    reads = []

    def capture(q, k, v):
        reads.append((q, k, v))
        return q

    monkeypatch.setattr(causal_model, "attention", capture)
    # V carries the absolute token ID. Give each head distinct features.
    tokens = torch.randn(1, 963 * 6, 2, 12)
    tokens[0, :, :, 0] = torch.arange(963 * 6)[:, None]
    for first in range(0, 963, 3):
        start = first * 6
        end = start + block
        phases = causal_model.window_rope_freqs(tiny_wan.freqs, (3, 2, 3), start, history)
        # Exercise four denoise calls and a refresh near every boundary.
        repeats = 5 if first <= 21 or first in (240, 960) else 1
        for _ in range(repeats):
            layer(tokens[:, start:end].flatten(2), grid, tiny_wan.freqs,
                  kv_cache=cache, current_start=start, history=history, window_freqs=phases)
        if repeats == 1:
            reads.clear()
            continue

        retained = torch.cat((torch.arange(block), torch.arange(max(block, end - 54), end)))
        raw = tokens[:, retained]
        assert torch.equal(cache["k"][:, :len(retained)], raw)
        assert torch.equal(cache["v"][:, :len(retained)], raw)
        # Independent reference: rotate each three-frame block at its original
        # position up to frame 20, then pin the tail to the training ceiling.
        offsets = [0] + list(range(max(3, min(first, 18) - 6), min(first, 18) + 1, 3))
        expected = torch.cat([
            causal_model.causal_rope_apply(chunk, grid, tiny_wan.freqs, offset)
            for chunk, offset in zip(raw.split(block, 1), offsets)
        ], 1)
        subsets = []
        for q, k, v in reads:
            torch.testing.assert_close(q, expected[:, -block:])
            assert torch.equal(v[:, :block], raw[:, :block])
            assert torch.equal(v[:, -block:], raw[:, -block:])
            if first < 6:
                torch.testing.assert_close(k, expected)
                continue
            for head in range(2):
                ids = v[0, :, head, 0].long().contiguous()
                index = torch.searchsorted(retained, ids)
                assert index.unique().numel() == 2 * block + (len(retained) - 2 * block) // 2
                torch.testing.assert_close(v[0, :, head], raw[0, index, head])
                torch.testing.assert_close(k[0, :, head], expected[0, index, head])
                subsets.append(tuple(ids[block:-block].sort().values.tolist()))
        if first >= 6:
            assert len(set(subsets)) == 2 * repeats
        reads.clear()
