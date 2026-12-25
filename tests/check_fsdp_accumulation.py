"""Optional two-process CPU test. Gloo needs local loopback and shared memory."""
from datetime import timedelta
import socket
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from trainer.distillation import Trainer, accumulation_steps
from utils.distributed import EMA_FSDP


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2,
                            rank=rank, timeout=timedelta(seconds=60))
    try:
        reference = torch.nn.Linear(2, 1, bias=False)
        torch.nn.init.constant_(reference.weight, 0.25)
        linear = torch.nn.Linear(2, 1, bias=False)
        linear.load_state_dict(reference.state_dict())
        model = FSDP(linear, device_id=torch.device("cpu"), use_orig_params=True)
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.03)
        ema = reference.weight.detach().clone()

        trainer = Trainer.__new__(Trainer)
        trainer.accumulation_steps = accumulation_steps(64, dist.get_world_size(), 4)
        trainer.generator_optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
        trainer.generator_ema = EMA_FSDP(model, decay=0.9)
        trainer.max_grad_norm_generator = 0.5
        trainer.model = SimpleNamespace(generator=model, sample_exit_steps=lambda: [1])

        def microbatch_loss(x, train_generator, exits):
            loss = (model(x) - 0.6).square().mean()
            return loss, {"dmdtrain_gradient_norm": loss.detach()}

        trainer._microbatch_loss = microbatch_loss
        # The second update exceeds the clipping threshold. Check both sides.
        for step in range(2):
            inputs = torch.arange(128).float().reshape(64, 2) / 97 + step
            trainer.dataloader = iter(inputs[rank::2].contiguous().split(4))
            metrics = trainer._optimizer_step(train_generator=True)

            optimizer.zero_grad()
            (reference(inputs) - 0.6).square().mean().backward()
            norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5)
            optimizer.step()
            ema.mul_(0.9).add_(reference.weight.detach(), alpha=0.1)
            torch.testing.assert_close(metrics["generator_grad_norm"], norm)
            with FSDP.summon_full_params(model, writeback=False):
                torch.testing.assert_close(model.module.weight, reference.weight)
            torch.testing.assert_close(trainer.generator_ema.state_dict()["weight"], ema)
    finally:
        dist.destroy_process_group()


def test_two_rank_accumulation(tmp_path, monkeypatch):
    for _, name in socket.if_nameindex():
        if name in ("lo", "lo0"):
            monkeypatch.setenv("GLOO_SOCKET_IFNAME", name)
            break
    address = (tmp_path / "rendezvous").as_uri()
    torch.multiprocessing.spawn(_worker, args=(address,), nprocs=2)
