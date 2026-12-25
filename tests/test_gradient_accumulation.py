"""CPU checks for the actual distillation trainer, with tiny unsharded modules."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler

from train import parse_args
from trainer import distillation
from utils.dataset import cycle


@pytest.mark.parametrize("ranks, batch, expected", [(8, 1, 8), (16, 1, 4), (32, 1, 2),
                                                    (64, 1, 1), (8, 2, 4)])
def test_accumulation_count(ranks, batch, expected):
    assert distillation.accumulation_steps(64, ranks, batch) == expected


@pytest.mark.parametrize("ranks, batch", [(3, 1), (64, 2), (0, 1), (8, 0), (8, -1)])
def test_invalid_batch(ranks, batch):
    with pytest.raises(ValueError):
        distillation.accumulation_steps(64, ranks, batch)


def test_drop_incomplete_rank_microbatch_and_update_tails():
    # 79 => 39 per rank => 9 full batches of 4 => one group of 8.
    data = list(range(79))
    loaders = []
    for rank in range(2):
        sampler = DistributedSampler(data, num_replicas=2, rank=rank, drop_last=True)
        loader = DataLoader(data, sampler=sampler, batch_size=4, drop_last=True)
        loaders.append(cycle(loader, accumulation_steps=8))
    for epoch in (0, 1):
        samples = torch.cat([next(loader) for _ in range(8) for loader in loaders])
        expected = torch.randperm(len(data), generator=torch.Generator().manual_seed(epoch))
        assert len(samples.unique()) == 64
        assert sorted(samples.tolist()) == sorted(expected[:64].tolist())


@pytest.mark.parametrize("size", [0, 63])
def test_too_few_samples_rejected_before_loading_models(tmp_path, size):
    path = tmp_path / "train.txt"
    path.write_text("prompt\n" * size)
    trainer = distillation.Trainer.__new__(distillation.Trainer)
    trainer.config = SimpleNamespace(data_path=path, total_batch_size=64)
    with pytest.raises(ValueError, match="64 samples"):
        trainer._build_dataloader()


class Linear(torch.nn.Linear):
    def __init__(self):
        super().__init__(1, 1, bias=False)
        self.weight.data.fill_(0.25)
        self.clips = 0

    def clip_grad_norm_(self, max_norm):
        self.clips += 1
        return torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = Linear()
        self.fake_score = Linear()
        self.draws = 0
        self.calls = []

    def text_encoder(self, text_prompts):
        return {"inputs": torch.as_tensor(text_prompts).reshape(-1, 1)}

    def sample_exit_steps(self):
        self.draws += 1
        return [self.draws]

    def _loss(self, module, conditional_dict, exit_steps, **kwargs):
        x = conditional_dict["inputs"]
        self.calls.append((module, exit_steps, x))
        loss = (module(x) - 1).square().mean()
        return loss, {"dmdtrain_gradient_norm": loss.detach()}

    def generator_loss(self, **kwargs):
        return self._loss(self.generator, **kwargs)

    def critic_loss(self, **kwargs):
        return self._loss(self.fake_score, **kwargs)


def make_trainer(steps):
    t = distillation.Trainer.__new__(distillation.Trainer)
    t.config = SimpleNamespace(
        image_or_video_shape=[1, 21, 1, 1, 1], negative_prompt=0,
        dfake_gen_update_ratio=5, log_iters=2, gc_interval=100, no_save=True,
        ema_weight=0.9, ema_start_step=2)
    t.model = TinyModel()
    t.is_main_process = t.disable_wandb = True
    t.previous_time = t.generator_ema = None
    t.step, t.max_steps, t.world_size = 0, 5, 1
    t.accumulation_steps = steps
    t.max_grad_norm_generator = t.max_grad_norm_critic = 0.2
    t.generator_optimizer = torch.optim.SGD(t.model.generator.parameters(), lr=0.1)
    t.critic_optimizer = torch.optim.SGD(t.model.fake_score.parameters(), lr=0.1)
    samples = torch.arange(64 * 10).float() / 64
    t.dataloader = iter({"prompts": x} for x in samples.split(64 // steps))
    return t


@pytest.mark.parametrize("train_generator", [True, False])
def test_accumulated_gradients_and_parameters_match_full_batch(train_generator):
    full, split = make_trainer(1), make_trainer(8)
    metrics = [t._optimizer_step(train_generator) for t in (full, split)]
    torch.testing.assert_close(*metrics)
    assert all(not v.requires_grad for v in metrics[1].values())
    assert split.model.draws == 1
    assert len(split.model.calls) == 8
    assert all(exits == [1] for _, exits, _ in split.model.calls)
    for model in (full.model, split.model):
        assert model.generator.clips + model.fake_score.clips == 1
    for a, b in zip(full.model.parameters(), split.model.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
        torch.testing.assert_close(a, b)


class TinyEMA:
    def __init__(self, model, decay):
        self.model = model
        self.updates = 0

    def update(self, model):
        assert model is self.model
        self.updates += 1

    def state_dict(self):
        return {"_fsdp_wrapped_module.weight": self.model.weight.detach()}


def test_iteration_cadence_data_ema_and_final_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(distillation, "EMA_FSDP", TinyEMA)
    monkeypatch.setattr(distillation, "fsdp_state_dict", lambda module: module.state_dict())
    t = make_trainer(8)
    t.config.no_save = False
    t.output_path = tmp_path
    t.train()
    assert t.step == 5 and t.model.draws == 6
    assert t.model.generator.clips == 1 and t.model.fake_score.clips == 5
    assert t.generator_ema.updates == 0
    assert [m for m, _, _ in t.model.calls] == [t.model.generator] * 8 + [t.model.fake_score] * 40
    assert [s for _, s, _ in t.model.calls] == [[i] for i in range(1, 7) for _ in range(8)]
    assert len(torch.cat([x for _, _, x in t.model.calls]).unique()) == 384

    def load(step):
        return torch.load(tmp_path / f"checkpoint_model_{step:06d}" / "model.pt", weights_only=True)

    assert set(load(2)) == {"generator", "critic"}
    assert set(load(5)) == {"generator", "critic", "generator_ema"}
    t.max_steps = 6
    t.train()
    assert t.generator_ema.updates == 1
    Linear().load_state_dict(load(6)["generator_ema"], strict=True)


def test_cli_training_overrides():
    args = ["--config_path", "cfg.yaml"]
    assert parse_args(args).train_dropout_rate is None
    options = parse_args(args + ["--max_steps", "1", "--train_dropout_rate", "0"])
    assert options.max_steps == 1 and options.train_dropout_rate == 0
    for bad_args in (["--max_steps", "0"], ["--train_dropout_rate", "1"]):
        with pytest.raises(SystemExit):
            parse_args(args + bad_args)
