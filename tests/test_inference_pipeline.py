"""CPU checks of the causal loop, per-video state and real MP4 encoding."""
from types import SimpleNamespace

import av
from omegaconf import OmegaConf
import pytest
import torch

from inference import load_generator, parse_args, prompt_shard
from pipeline import CausalInferencePipeline
from utils import wan_wrapper
from utils.dropout_forcing import sample_history_kv, update_window
from utils.scheduler import FlowMatchScheduler
from utils.video_output import cached_decoder, mp4_writer, video_lengths
from wan.modules.vae import WanVAE_


@pytest.mark.parametrize("seconds,latents,frames", [(5, 21, 80), (60, 243, 960), (240, 963, 3840)])
def test_length_presets(seconds, latents, frames, tmp_path):
    assert video_lengths(seconds) == (latents, frames)
    assert video_lengths(num_output_frames=latents) == (latents, 4 * latents - 3)
    assert 4 * (latents - 3) - 3 < frames <= 4 * latents - 3
    path = tmp_path / "preset.mp4"
    block = torch.zeros(1, 12, 3, 16, 16)
    with mp4_writer(path, frames) as write:
        write(block[:, :9])
        for _ in range(latents // 3 - 1):
            write(block)
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        assert video.frames == frames
        assert video.duration * video.time_base == seconds


def test_cli_lengths_and_ratio():
    base = ["--config_path", "config.yaml", "--data_path", "prompts.txt", "--output_folder", "videos"]
    assert parse_args(base + ["--duration", "60"]).duration == 60
    with pytest.raises(SystemExit):
        parse_args(base + ["--duration", "60", "--num_output_frames", "243"])
    with pytest.raises(SystemExit):
        parse_args(base + ["--inference_keep_ratio", "0"])


@pytest.mark.parametrize("prompts,workers", [(7, 4), (1, 4)])
def test_sharding(monkeypatch, prompts, workers):
    indices = []
    monkeypatch.setenv("WORLD_SIZE", str(workers))
    for rank in range(workers):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", str(rank % 2))
        indices.extend(prompt_shard(prompts))
    assert sorted(indices) == list(range(prompts))


def test_strict_checkpoint_selection(tmp_path):
    model = torch.nn.Linear(1, 1, bias=False)
    path = tmp_path / "model.pt"
    regular = {"weight": torch.ones(1, 1)}
    ema = {"weight": torch.zeros(1, 1)}
    torch.save({"generator": regular}, path)
    with pytest.raises(ValueError, match="generator_ema"):
        load_generator(model, path, True)
    torch.save({"generator": regular, "generator_ema": ema}, path)
    load_generator(model, path, False)
    assert model.weight.item() == 1
    load_generator(model, path, True)
    assert model.weight.item() == 0


class TinyGenerator:
    """One layer with two tokens per frame. Exercise the real cache operations."""
    def __init__(self):
        self.calls = []

    def get_scheduler(self):
        return FlowMatchScheduler(num_inference_steps=1000, shift=5.0)

    def __call__(self, noisy_image_or_video, timestep, current_start, kv_cache, crossattn_cache, **kwargs):
        cache = kv_cache[0]
        history = kwargs["history"]
        if current_start == 0 and timestep[0, 0] > 999:
            assert "stream_end" not in cache
            assert not crossattn_cache[0]["is_init"]
            assert cache["local_end_index"].item() == cache["global_end_index"].item() == 0
        crossattn_cache[0]["is_init"] = True
        kv = noisy_image_or_video.reshape(1, 6, 1, 1).expand(-1, -1, 12, 128)
        k, v = update_window(cache, current_start, kv, kv, 2, history)
        active, _ = sample_history_kv(k, v, history.sink_frames * 2, 6, history)
        self.calls.append((current_start, timestep[0, 0].item(), active.size(1), history))
        return None, noisy_image_or_video


def test_all_calls_use_history_and_next_prompt_resets_state():
    config = OmegaConf.load("configs/dropout_forcing_dmd.yaml")
    generator = TinyGenerator()
    pipeline = CausalInferencePipeline(config, "cpu", generator, lambda text_prompts: {}, object())
    pipeline.num_transformer_blocks = 1
    pipeline.frame_seq_length = 2
    noise = torch.ones(1, 24, 2, 1, 1)
    videos = []
    for ratio in (0.5, 1.0):
        pipeline.inference_keep_ratio = ratio
        generator.calls.clear()
        torch.manual_seed(0)
        rng = torch.Generator().manual_seed(987)
        blocks = []
        result = pipeline.inference(noise, ["a"], kv_generator=rng, on_latent_chunk=blocks.append)
        assert result is None
        assert len(blocks) == 8
        videos.append(torch.cat(blocks, dim=1))
        history = generator.calls[0][-1]
        assert history.generator is rng
        assert all(call[-1] is history for call in generator.calls)
        assert [call[0] for call in generator.calls] == [i * 6 for i in range(8) for _ in range(5)]
        assert all(call[1] == 0 for call in generator.calls[4::5])
        lengths = [6, 12, 15, 18] if ratio == 0.5 else [6, 12, 18, 24]
        assert [call[2] for call in generator.calls] == [n for n in lengths + [lengths[-1]] * 4 for _ in range(5)]
        assert pipeline.kv_cache1[0]["k"].shape[1] == 24
    # The stub ignores attention output, so this checks the diffusion RNG
    # stream stays identical even when only one run draws random KV indices.
    torch.testing.assert_close(*videos)


def test_direct_inference_advances_private_kv_rng_between_videos():
    config = OmegaConf.load("configs/dropout_forcing_dmd.yaml")
    generator = TinyGenerator()
    pipeline = CausalInferencePipeline(config, "cpu", generator, lambda text_prompts: {}, object())
    pipeline.num_transformer_blocks = 1
    pipeline.frame_seq_length = 2
    noise = torch.ones(1, 12, 2, 1, 1)

    def run(rng=None):
        pipeline.inference(noise, ["a"], kv_generator=rng, on_latent_chunk=lambda chunk: None)
        return generator.calls[-1][-1].generator.get_state()

    torch.manual_seed(67)
    first, second = run(), run()
    assert not torch.equal(first, second)
    # Supplying a private stream still supports exact paired comparisons.
    explicit = torch.Generator().manual_seed(67 ^ 0x80000000)
    assert torch.equal(first, run(explicit))
    assert torch.equal(second, run(explicit))


def test_full_video_and_latents_api():
    config = OmegaConf.load("configs/dropout_forcing_dmd.yaml")
    generator = TinyGenerator()
    vae = SimpleNamespace(decode_to_pixel=lambda x, use_cache: x)
    pipeline = CausalInferencePipeline(config, "cpu", generator, lambda text_prompts: {}, vae)
    pipeline.num_transformer_blocks = 1
    pipeline.frame_seq_length = 2
    noise = torch.ones(1, 3, 2, 1, 1)
    video, latents = pipeline.inference(noise, ["prompt"], return_latents=True)
    assert latents.shape == noise.shape
    torch.testing.assert_close(video, (latents * 0.5 + 0.5).clamp(0, 1))


@torch.no_grad()
def test_cached_wan_decode_and_mp4(monkeypatch, tmp_path):
    # Real temporal upsampling and convolution caches, reduced channel widths.
    monkeypatch.setattr(wan_wrapper, "_video_vae", lambda **_: WanVAE_(
        dim=4, z_dim=16, num_res_blocks=1, temperal_downsample=[False, True, True]))
    vae = wan_wrapper.WanVAEWrapper()
    latents = torch.randn(1, 6, 16, 2, 2)
    expected = vae.decode_to_pixel(latents) * 0.5 + 0.5
    chunks = []
    with cached_decoder(vae, chunks.append) as decode:
        for block in latents.split(3, dim=1):
            decode(block)
    assert [x.size(1) for x in chunks] == [9, 12]
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected)

    path = tmp_path / "test.mp4"
    with mp4_writer(path, 20) as write:
        for chunk in chunks:
            write(chunk)
    with av.open(str(path)) as container:
        assert container.streams.video[0].average_rate == 16
        assert len(list(container.decode(video=0))) == 20

    with pytest.raises(RuntimeError, match="Decoded only"):
        with mp4_writer(path, 20) as write, cached_decoder(vae, write) as decode:
            decode(latents[:, :3])
    assert all(feature is None for feature in vae.model._feat_map)
    assert list(tmp_path.iterdir()) == [path]
    with av.open(str(path)) as container:
        assert len(list(container.decode(video=0))) == 20
