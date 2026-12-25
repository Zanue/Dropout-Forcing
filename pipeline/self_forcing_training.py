from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Sequence

import torch
import torch.distributed as dist

from utils.dropout_forcing import TrainingHistory, sample_step_masks

if TYPE_CHECKING:
    from utils.scheduler import FlowMatchScheduler
    from utils.wan_wrapper import WanDiffusionWrapper


class SelfForcingTrainingPipeline:
    def __init__(self,
                 denoising_step_list: List[int],
                 scheduler: FlowMatchScheduler,
                 generator: WanDiffusionWrapper,
                 num_frame_per_block=3,
                 same_step_across_blocks: bool = False,
                 last_step_only: bool = False,
                 num_max_frames: int = 21,
                 context_noise: int = 0,
                 train_dropout_rate: float = 0.5,
                 **kwargs):
        super().__init__()
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]  # remove the zero timestep for inference

        # Wan specific hyperparameters
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.train_dropout_rate = train_dropout_rate
        self.mask_generator = None

        self.kv_cache1 = None
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        self.kv_cache_size = num_max_frames * self.frame_seq_length

    def generate_and_sync_list(self, num_blocks, num_denoising_steps, device):
        rank = dist.get_rank() if dist.is_initialized() else 0

        if rank == 0:
            # Generate random indices
            indices = torch.randint(
                low=0,
                high=num_denoising_steps,
                size=(num_blocks,),
                device=device
            )
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)

        if dist.is_initialized():
            dist.broadcast(indices, src=0)
        return indices.tolist()

    def inference_with_trajectory(
            self,
            noise: torch.Tensor,
            return_sim_step: bool = False,
            exit_steps: Optional[Sequence[int]] = None,
            **conditional_dict
    ) -> torch.Tensor:
        batch_size, num_frames, num_channels, height, width = noise.shape
        if num_frames % self.num_frame_per_block:
            raise ValueError("Training requires complete latent chunks")
        num_blocks = num_frames // self.num_frame_per_block
        output = torch.zeros(
            [batch_size, num_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Release the previous microbatch before allocating another full cache.
        self.kv_cache1 = None
        self.crossattn_cache = None
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        self._initialize_crossattn_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )

        # Only the exit schedule is shared across microbatches. Every rollout
        # draws its own mask per sample, denoising step and absolute token.
        num_denoising_steps = len(self.denoising_step_list)
        drop_rate = self.train_dropout_rate
        masks = None
        if drop_rate:
            # A separate stream keeps the diffusion noise paired with the r=0
            # control. The trainer has already seeded each rank independently.
            if self.mask_generator is None or self.mask_generator.device != noise.device:
                self.mask_generator = torch.Generator(device=noise.device)
                self.mask_generator.manual_seed(torch.initial_seed() ^ 0x40000000)
            masks = sample_step_masks(
                num_denoising_steps, batch_size, num_frames * self.frame_seq_length,
                drop_rate, noise.device, generator=self.mask_generator,
            )

        def history_args(step, *, refresh):
            mask = masks[step] if masks is not None else None
            return {"history": TrainingHistory(mask=mask, drop_rate=drop_rate, refresh=refresh)}

        current_start_frame = 0
        current_num_frames = self.num_frame_per_block
        if exit_steps is None:
            exit_steps = self.generate_and_sync_list(num_blocks, num_denoising_steps, noise.device)
        start_gradient_frame_index = num_frames - 21

        for block_index in range(num_blocks):
            start = current_start_frame
            noisy_input = noise[:, start:start + current_num_frames]
            exit_step = exit_steps[0 if self.same_step_across_blocks else block_index]
            if not 0 <= exit_step < num_denoising_steps:
                raise ValueError(f"Invalid denoising exit step {exit_step}")

            # Backprop only through this block's exit prediction, never through
            # earlier denoising steps or the critic's no-grad rollout.
            for index, current_timestep in enumerate(self.denoising_step_list):
                timestep = torch.ones(
                    [batch_size, current_num_frames], device=noise.device, dtype=torch.int64
                ) * current_timestep
                with_grad = (torch.is_grad_enabled() and index == exit_step
                             and current_start_frame >= start_gradient_frame_index)
                with torch.set_grad_enabled(with_grad):
                    _, denoised_pred = self.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        **history_args(index, refresh=False),
                    )
                if index == exit_step:
                    break
                noisy_input = self.scheduler.add_noise(
                    denoised_pred.flatten(0, 1),
                    torch.randn_like(denoised_pred.flatten(0, 1)),
                    self.denoising_step_list[index + 1] * torch.ones(
                        [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                ).unflatten(0, denoised_pred.shape[:2])

            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Only the refresh commits clean K/V. Reuse the actual exit mask
            # even though the context timestep is typically zero.
            with torch.no_grad():
                context_timestep = torch.ones_like(timestep) * self.context_noise
                # Preserve Self Forcing's RNG progression even when the clean
                # refresh skips its scheduler, whose last sigma can be nonzero.
                refresh_noise = torch.randn_like(denoised_pred.flatten(0, 1))
                if self.context_noise == 0:
                    context = denoised_pred.detach()
                else:
                    context = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1), refresh_noise, context_timestep.flatten(),
                    ).unflatten(0, denoised_pred.shape[:2])
                self.generator(
                    noisy_image_or_video=context,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    **history_args(exit_step, refresh=True),
                )

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        # Step 3.5: Return the denoised timestep
        if not self.same_step_across_blocks:
            denoised_timestep_from, denoised_timestep_to = None, None
        else:
            def schedule_index(step):
                timesteps = self.scheduler.timesteps
                target = torch.as_tensor(self.denoising_step_list[step], device=timesteps.device)
                return 1000 - torch.argmin((timesteps - target).abs()).item()

            denoised_timestep_from = schedule_index(exit_steps[0])
            denoised_timestep_to = (schedule_index(exit_steps[0] + 1)
                                    if exit_steps[0] + 1 < num_denoising_steps else 0)

        if return_sim_step:
            return output, denoised_timestep_from, denoised_timestep_to, exit_steps[0] + 1

        return output, denoised_timestep_from, denoised_timestep_to

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
