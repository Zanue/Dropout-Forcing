"""Exercise both DMD loss paths with a CPU denoiser and the real rollout."""
from types import SimpleNamespace

import torch

from model.dmd import DMD
from pipeline.self_forcing_training import SelfForcingTrainingPipeline
from utils.scheduler import FlowMatchScheduler


class TinyDenoiser(torch.nn.Module):
    def __init__(self, scale=0.5):
        super().__init__()
        self.model = torch.nn.Identity()
        self.scale = torch.nn.Parameter(torch.tensor(scale))
        self.calls = []

    def forward(self, noisy_image_or_video, conditional_dict, timestep, **kwargs):
        self.calls.append((kwargs.get("current_start"), kwargs.get("history"), torch.is_grad_enabled()))
        return None, noisy_image_or_video * self.scale


def make_pipeline(rate):
    pipeline = SelfForcingTrainingPipeline(
        torch.tensor([1000, 750, 500, 250]), FlowMatchScheduler(), TinyDenoiser(),
        train_dropout_rate=rate)
    pipeline.num_transformer_blocks = 0  # TinyDenoiser has no attention layers
    pipeline.frame_seq_length = 2
    return pipeline


def test_shared_masks_and_distinct_block_exits():
    pipeline = make_pipeline(0.5)
    exits = [0, 3, 1]
    noise = torch.ones(2, 9, 1, 1, 1)
    video, _, _ = pipeline.inference_with_trajectory(noise, exit_steps=exits)
    video.sum().backward()
    assert pipeline.generator.scale.grad is not None
    calls = iter(pipeline.generator.calls)
    pointers = {}
    for chunk, exit_step in enumerate(exits):
        for step in range(exit_step + 1):
            start, history, grad = next(calls)
            assert start == 6 * chunk
            assert grad == (step == exit_step)
            assert not history.refresh and history.drop_rate == 0.5
            assert history.mask.dtype == torch.bool and history.mask.shape == (2, 18)
            pointer = history.mask.data_ptr()
            assert pointers.setdefault(step, pointer) == pointer
        start, refresh, grad = next(calls)
        assert start == 6 * chunk and refresh.refresh and not grad
        assert refresh.mask.data_ptr() == pointers[exit_step]
    assert next(calls, None) is None
    assert len(set(pointers.values())) == 4


def test_zero_rate_keeps_clean_history_without_sampling():
    pipeline = make_pipeline(0.0)
    noise = torch.ones(2, 6, 1, 1, 1)
    video, _, _ = pipeline.inference_with_trajectory(noise, exit_steps=[0, 0])
    assert pipeline.mask_generator is None
    assert all(h.mask is None and h.drop_rate == 0 for _, h, _ in pipeline.generator.calls)
    torch.testing.assert_close(video, noise * pipeline.generator.scale)


def test_zero_context_noise_refresh_is_clean_and_preserves_random_stream():
    noise = torch.ones(2, 6, 1, 1, 1)
    rng_states = []
    for rate in (0.0, 0.5):
        pipeline = make_pipeline(rate)
        pipeline.scheduler = FlowMatchScheduler(
            num_inference_steps=1000, shift=5.0, sigma_min=0, extra_one_step=True)
        assert pipeline.scheduler.sigmas[-1] > 0
        pipeline.same_step_across_blocks = True
        inputs = []
        pipeline.generator.register_forward_pre_hook(
            lambda module, args, kwargs: inputs.append(kwargs["noisy_image_or_video"]),
            with_kwargs=True)
        torch.manual_seed(75)
        for _ in range(2):
            video, _, _ = pipeline.inference_with_trajectory(noise, exit_steps=[1])
            refreshed = torch.cat([inputs[-4], inputs[-1]], dim=1)
            assert torch.equal(refreshed, video)
        if rate:
            masks = [call[1].mask for call in pipeline.generator.calls]
            assert not torch.equal(masks[0], masks[6])  # One fresh draw per rollout
        rng_states.append(torch.random.get_rng_state())
    assert all(torch.equal(state, rng_states[0]) for state in rng_states)


def test_dmd_both_updates_use_masked_rollouts(monkeypatch):
    def init_models(self, args, device):
        self.generator = TinyDenoiser()
        self.real_score = TinyDenoiser(0.9).requires_grad_(False)
        self.fake_score = TinyDenoiser(0.2)
        self.scheduler = FlowMatchScheduler(num_inference_steps=1000, shift=5.0)

    monkeypatch.setattr(DMD, "_initialize_models", init_models)
    args = SimpleNamespace(
        mixed_precision=False, num_training_frames=21, num_frame_per_block=3,
        denoising_step_list=[1000, 750, 500, 250], warp_denoising_step=True,
        num_train_timestep=1000, guidance_scale=3.0, denoising_loss_type="flow",
        same_step_across_blocks=True,
        last_step_only=False, gradient_checkpointing=False, context_noise=0,
        train_dropout_rate=0.5)
    model = DMD(args, torch.device("cpu")).eval()
    assert len(model.sample_exit_steps()) == 7
    model.inference_pipeline.num_transformer_blocks = 0
    model.inference_pipeline.frame_seq_length = 2
    inputs = dict(image_or_video_shape=[2, 21, 1, 1, 1], conditional_dict={},
                  unconditional_dict={}, exit_steps=[1])
    pointers = []
    for loss_fn, target in [(model.generator_loss, model.generator),
                            (model.critic_loss, model.fake_score)]:
        loss, _ = loss_fn(**inputs)
        loss.backward()
        assert target.scale.grad is not None and target.scale.grad.isfinite()
        calls = model.generator.calls[-21:]  # Two denoising steps and one refresh per chunk
        assert [grad for _, _, grad in calls] == [False, target is model.generator, False] * 7
        assert [h.refresh for _, h, _ in calls] == [False, False, True] * 7
        pointers.append(calls[0][1].mask.data_ptr())
        assert all(h is None for score in (model.fake_score, model.real_score)
                   for _, h, _ in score.calls)
    assert pointers[0] != pointers[1]


def test_rank_zero_shares_exit_schedule(monkeypatch):
    pipeline = make_pipeline(0.5)
    shared = []
    rank = 0

    def broadcast(indices, src):
        assert src == 0
        if rank == 0:
            shared.append(indices.clone())
        else:
            indices.copy_(shared[0])

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    schedule = pipeline.generate_and_sync_list(7, 4, "cpu")
    rank = 1
    assert schedule == pipeline.generate_and_sync_list(7, 4, "cpu")
    assert len(shared) == 1
