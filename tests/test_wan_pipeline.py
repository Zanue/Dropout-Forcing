"""One CPU training step, strict checkpoint reload and a streaming rollout."""
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from inference import load_generator
from pipeline import CausalInferencePipeline, SelfForcingTrainingPipeline
from utils.wan_wrapper import WanDiffusionWrapper
from wan.modules import causal_model, model


def cpu_attention(q, k, v, **kwargs):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def test_train_reload_and_generate_bf16(monkeypatch, tmp_path):
    def tiny_model(*args, **kwargs):
        net = causal_model.CausalWanModel(
            dim=24, num_heads=2, num_layers=2, ffn_dim=48, text_dim=8,
            text_len=4, freq_dim=8, in_dim=2, out_dim=2)
        torch.nn.init.normal_(net.head.head.weight, std=0.1)
        return net

    def tiny_cache(self, batch_size, dtype, device):
        length = getattr(self, "window_frames", 21) * self.frame_seq_length
        self.kv_cache1 = [dict(
            k=torch.zeros(batch_size, length, 2, 12, dtype=dtype),
            v=torch.zeros(batch_size, length, 2, 12, dtype=dtype),
            global_end_index=torch.zeros(1, dtype=torch.long),
            local_end_index=torch.zeros(1, dtype=torch.long),
        ) for _ in self.generator.model.blocks]

    monkeypatch.setattr(causal_model.CausalWanModel, "from_pretrained", tiny_model)
    monkeypatch.setattr(model, "flash_attention", cpu_attention)
    monkeypatch.setattr(causal_model, "attention", cpu_attention)
    for cls in (CausalInferencePipeline, SelfForcingTrainingPipeline):
        monkeypatch.setattr(cls, "_initialize_kv_cache", tiny_cache)

    torch.manual_seed(31)
    config = OmegaConf.load("configs/dropout_forcing_dmd.yaml")
    text = dict(prompt_embeds=torch.randn(1, 4, 8, dtype=torch.bfloat16))
    noise = torch.randn(1, 24, 2, 4, 4, dtype=torch.bfloat16)
    generator = WanDiffusionWrapper(is_causal=True, **config.model_kwargs).bfloat16()
    generator.enable_gradient_checkpointing()
    scheduler = generator.get_scheduler()
    steps = scheduler.timesteps[1000 - torch.tensor(config.denoising_step_list)]
    train = SelfForcingTrainingPipeline(
        steps, scheduler, generator, train_dropout_rate=config.train_dropout_rate)
    train.num_transformer_blocks, train.frame_seq_length = 2, 4
    optimizer = torch.optim.SGD(generator.parameters(), lr=0.01)
    exits = [0, 1, 2, 3, 0, 1, 2]
    calls = []
    training_kv = causal_model.training_kv

    def inspect_history(cache, start, key, value, history):
        k, v = training_kv(cache, start, key, value, history)
        calls.append((start, history.mask.data_ptr(), history.refresh))
        expected = cache["v"][:, :start] * history.mask[:, :start, None, None] * 2
        assert torch.equal(k[:, :start], cache["k"][:, :start])
        assert torch.equal(v[:, :start], expected)
        assert torch.equal(v[:, start:], value)
        return k, v

    monkeypatch.setattr(causal_model, "training_kv", inspect_history)
    prediction, _, _ = train.inference_with_trajectory(
        noise[:, :21], exit_steps=exits, **text)
    # Both layers must use the same mask pointer for step s in every
    # chunk, including refresh at the exit step and backward recomputation.
    masks = {}
    expected_replay = []
    forward = iter(calls)
    for chunk, exit_step in enumerate(exits):
        for step in range(exit_step + 2):
            refresh = step > exit_step
            for _ in generator.model.blocks:
                start, ptr, committed = next(forward)
                assert (start, committed) == (chunk * 12, refresh)
                assert masks.setdefault(min(step, exit_step), ptr) == ptr
                if step == exit_step:
                    expected_replay.append((start, ptr, False))
    assert next(forward, None) is None
    assert len(set(masks.values())) == 4
    calls.clear()
    prediction.float().square().mean().backward()
    assert sorted(calls) == sorted(expected_replay)
    assert generator.model.blocks[0].self_attn.v.weight.grad.norm() > 0
    before = generator.model.head.head.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, generator.model.head.head.weight)
    path = tmp_path / "model.pt"
    torch.save({"generator": generator.state_dict()}, path)

    inference = CausalInferencePipeline(
        config, "cpu", text_encoder=lambda text_prompts: text, vae=object()).bfloat16()
    inference.num_transformer_blocks, inference.frame_seq_length = 2, 4
    load_generator(inference.generator, path, use_ema=False)
    assert torch.equal(inference.generator.model.head.head.weight, generator.model.head.head.weight)

    @torch.no_grad()
    def generate(kv_seed):
        torch.manual_seed(7)
        blocks = []
        inference.inference(noise, ["test"], kv_generator=torch.Generator().manual_seed(kv_seed),
                            on_latent_chunk=blocks.append)
        return torch.cat(blocks, dim=1)

    result = generate(17)
    assert result.shape == noise.shape and result.dtype == noise.dtype and result.isfinite().all()
    assert torch.equal(result, generate(17))
    changed = generate(18)
    # Only the third block and later have eligible non-sink history.
    assert torch.equal(result[:, :6], changed[:, :6])
    assert not torch.equal(result[:, 6:], changed[:, 6:])


def test_text_encoder_and_score_model(monkeypatch):
    """Exercise the text and noncausal DMD dependencies without model downloads."""
    from wan.modules.t5 import umt5_xxl

    monkeypatch.setattr(model, "flash_attention", cpu_attention)
    encoder = umt5_xxl(vocab=32, dim=8, dim_attn=8, dim_ffn=16, num_heads=2, num_layers=1).eval()
    ids = torch.arange(4).reshape(1, 4)
    text = encoder(ids, torch.ones_like(ids)).detach()
    score = model.WanModel(
        dim=24, num_heads=2, num_layers=1, ffn_dim=48, text_dim=8,
        text_len=4, freq_dim=8, in_dim=2, out_dim=2)
    torch.nn.init.normal_(score.head.head.weight, std=0.1)
    score.enable_gradient_checkpointing()
    x = torch.randn(1, 2, 3, 4, 4)
    pred = score(x, t=torch.tensor([300]), context=text, seq_len=12)
    assert pred.shape == x.shape
    pred.square().mean().backward()
    assert score.blocks[0].cross_attn.v.weight.grad.norm() > 0
