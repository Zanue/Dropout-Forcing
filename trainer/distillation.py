import gc
import logging
import os
import time

import torch
import torch.distributed as dist

from utils.dataset import TextDataset, cycle
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed


def accumulation_steps(total_batch_size, world_size, batch_size):
    """Number of full, equally weighted local batches per optimizer update."""
    if any(type(n) is not int or n <= 0 for n in (total_batch_size, world_size, batch_size)):
        raise ValueError("total_batch_size, world_size and batch_size must be positive integers")
    steps, remainder = divmod(total_batch_size, world_size * batch_size)
    if remainder:
        raise ValueError(
            f"total_batch_size={total_batch_size} must be divisible by "
            f"world_size={world_size} × batch_size={batch_size}. "
            "Adjust the GPU count or per-GPU batch_size."
        )
    return steps


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if config.distribution_loss != "dmd":
            raise ValueError("Dropout Forcing requires distribution_loss=dmd")
        if not 0 <= config.train_dropout_rate < 1:
            raise ValueError("train_dropout_rate must be in [0, 1)")
        self.accumulation_steps = accumulation_steps(
            config.total_batch_size, self.world_size, config.batch_size)
        self.max_steps = config.max_steps
        if self.max_steps is not None and (type(self.max_steps) is not int or self.max_steps < 1):
            raise ValueError("max_steps must be a positive integer")

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        # Validate the dataset before loading the generator and 14B teacher.
        self.dataloader = self._build_dataloader()
        if self.is_main_process and not self.disable_wandb:
            import wandb
            from omegaconf import OmegaConf

            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        from model import DMD

        self.model = DMD(config, device=self.device)
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if self.model.num_training_frames > 21:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Initialize EMA only after loading the generator.
        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            self.model.generator.load_state_dict(
                state_dict, strict=True
            )

        self.generator_ema = None
        self._maybe_start_ema()

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

    def _build_dataloader(self):
        config = self.config
        dataset = TextDataset(config.data_path)
        if len(dataset) < config.total_batch_size:
            raise ValueError(
                f"Need at least {config.total_batch_size} samples for a full global batch. "
                f"Found {len(dataset)} in {config.data_path}."
            )
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=config.batch_size, sampler=sampler,
            drop_last=True, num_workers=8)
        if self.is_main_process:
            effective = self.world_size * config.batch_size * self.accumulation_steps
            print(f"Dataset: {len(dataset)} samples. Global batch: {effective} = "
                  f"{self.world_size} ranks × {config.batch_size} samples × "
                  f"{self.accumulation_steps} microbatches.")
        return cycle(loader, accumulation_steps=self.accumulation_steps)

    def _maybe_start_ema(self):
        if (self.generator_ema is None and (self.config.ema_weight or 0) > 0
                and self.step >= self.config.ema_start_step):
            self.generator_ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        if self.is_main_process:
            state_dict = {"generator": generator_state_dict, "critic": critic_state_dict}
            if self.generator_ema is not None and self.step > self.config.ema_start_step:
                # Match the unwrapped generator keys used for strict inference loads.
                state_dict["generator_ema"] = {
                    name.replace("_fsdp_wrapped_module.", "")
                        .replace("_checkpoint_wrapped_module.", "")
                        .replace("_orig_mod.", ""): value
                    for name, value in self.generator_ema.state_dict().items()
                }
            folder = os.path.join(self.output_path, f"checkpoint_model_{self.step:06d}")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, "model.pt")
            torch.save(state_dict, path)
            print("Model saved to", path)

    def _microbatch_loss(self, batch, train_generator, exit_steps):
        text_prompts = batch["prompts"]
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if getattr(self, "unconditional_batch_size", None) != batch_size:
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                self.unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                self.unconditional_batch_size = batch_size

        loss_fn = self.model.generator_loss if train_generator else self.model.critic_loss
        return loss_fn(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=self.unconditional_dict,
            exit_steps=exit_steps,
        )

    def _optimizer_step(self, train_generator):
        if train_generator:
            name = "generator"
            module = self.model.generator
            optimizer = self.generator_optimizer
            max_norm = self.max_grad_norm_generator
        else:
            name = "critic"
            module = self.model.fake_score
            optimizer = self.critic_optimizer
            max_norm = self.max_grad_norm_critic

        optimizer.zero_grad(set_to_none=True)
        # Keep the original rank-synchronized exit choice for the entire
        # effective batch. Generator and critic use separate draws and data.
        exits = self.model.sample_exit_steps()
        metrics = {}
        for _ in range(self.accumulation_steps):
            loss, log = self._microbatch_loss(next(self.dataloader), train_generator, exits)
            # FSDP reduces across ranks. Only divide by the local number of
            # microbatches, and keep only detached scalars for logging.
            (loss / self.accumulation_steps).backward()
            values = {f"{name}_loss": loss}
            if train_generator:
                values["dmdtrain_gradient_norm"] = log["dmdtrain_gradient_norm"]
            for key, value in values.items():
                metrics[key] = metrics.get(key, 0) + value.detach().float().mean()

        metrics = {key: value / self.accumulation_steps for key, value in metrics.items()}
        metrics[f"{name}_grad_norm"] = module.clip_grad_norm_(max_norm)
        optimizer.step()
        if train_generator and self.generator_ema is not None:
            self.generator_ema.update(module)
        return metrics

    def train(self):
        # Dropout Forcing is carried explicitly by the training pipeline.
        # Keep other stochastic layers disabled as in Self Forcing.
        self.model.eval()
        while self.max_steps is None or self.step < self.max_steps:
            if self.step % 20 == 0:
                torch.cuda.empty_cache()
            train_generator = self.step % self.config.dfake_gen_update_ratio == 0
            metrics = {}
            if train_generator:
                metrics.update(self._optimizer_step(train_generator=True))
            metrics.update(self._optimizer_step(train_generator=False))

            # One outer iteration is one completed critic update.
            self.step += 1
            self._maybe_start_ema()
            save_step = self.step % self.config.log_iters == 0 or self.step == self.max_steps
            if save_step and not self.config.no_save:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            if not self.disable_wandb or train_generator or save_step:
                self._log_metrics(metrics)
            if self.step % self.config.gc_interval == 0:
                if self.is_main_process:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

    def _log_metrics(self, metrics):
        values = torch.stack(list(metrics.values()))
        if self.world_size > 1:
            dist.all_reduce(values)
            values /= self.world_size
        if not self.is_main_process:
            return
        log = dict(zip(metrics, values.tolist()))
        now = time.monotonic()
        if self.previous_time is not None:
            log["per iteration time"] = (now - self.previous_time) / (self.step - self.previous_step)
        self.previous_time = now
        self.previous_step = self.step
        print(f"Step {self.step} " + " ".join(f"{key}={value:.5g}" for key, value in log.items()), flush=True)
        if not self.disable_wandb:
            import wandb

            wandb.log(log, step=self.step)
