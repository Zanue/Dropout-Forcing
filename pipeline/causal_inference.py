from typing import Callable, List, Optional
import torch

from utils.dropout_forcing import InferenceHistory
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper

from utils.memory import get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation


class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        # Step 1: Initialize all models
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True) if generator is None else generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.inference_keep_ratio = args.inference_keep_ratio
        self._kv_generator = None
        if getattr(args, "kv_cache_position_mode", "top_aligned") != "top_aligned":
            raise ValueError("Dropout Forcing requires kv_cache_position_mode=top_aligned")
        if self.num_frame_per_block != 3:
            raise ValueError("Dropout Forcing uses blocks of three latent frames")
        self.window_frames = getattr(args, "kv_cache_max_frames", 12)
        self.sink_frames = getattr(args, "kv_cache_sink", 3)
        self.train_frames = getattr(args, "kv_cache_train_frames", 21)
        if not (0 <= self.sink_frames <= self.window_frames - self.num_frame_per_block
                and self.window_frames <= self.train_frames):
            raise ValueError("The KV window must fit the sink and current block within the training range")

        print(f"KV inference with {self.num_frame_per_block} frames per block")

    @torch.no_grad()
    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        return_latents: bool = False,
        profile: bool = False,
        low_memory: bool = False,
        kv_generator: Optional[torch.Generator] = None,
        on_latent_chunk: Optional[Callable[[torch.Tensor], None]] = None,
    ):
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            return_latents (bool): Whether to return the latents.
            kv_generator: Optional private RNG for reproducible per-video KV
                selection. Otherwise the pipeline advances its own stream.
            on_latent_chunk: For streaming T2V, consume each completed latent
                block immediately instead of materializing an entire video.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
                It is normalized to be in the range [0, 1]. Streaming returns None.
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        if on_latent_chunk is not None and (return_latents or profile):
            raise ValueError("Streaming is for text-to-video without return_latents or profiling")
        if kv_generator is None:
            # Reset the cache for each video, but do not replay the same
            # historical token subsets on every call to the Python API.
            seed = torch.initial_seed() ^ 0x80000000
            if (self._kv_generator is None or self._kv_generator.device != noise.device
                    or self._kv_generator.initial_seed() != seed):
                self._kv_generator = torch.Generator(device=noise.device).manual_seed(seed)
            kv_generator = self._kv_generator
        history = InferenceHistory(
            keep_ratio=self.inference_keep_ratio,
            sink_frames=self.sink_frames,
            window_frames=self.window_frames,
            train_frames=self.train_frames,
            generator=kv_generator,
        )
        if num_frames % self.num_frame_per_block:
            raise ValueError("Expected whole three-frame chunks")
        num_blocks = num_frames // self.num_frame_per_block
        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(noise.device) + 5
            move_model_to_device_with_memory_preservation(
                self.text_encoder, target_device=noise.device, preserved_memory_gb=gpu_memory_preservation)

        if on_latent_chunk is None:
            output = torch.empty_like(noise)

        # Set up profiling if requested
        if profile:
            init_start = torch.cuda.Event(enable_timing=True)
            init_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            vae_start = torch.cuda.Event(enable_timing=True)
            vae_end = torch.cuda.Event(enable_timing=True)
            block_times = []
            block_start = torch.cuda.Event(enable_timing=True)
            block_end = torch.cuda.Event(enable_timing=True)
            init_start.record()

        # Step 1: Initialize KV cache to all zeros
        if (self.kv_cache1 is None or self.kv_cache1[0]["k"].size(0) != batch_size
                or self.kv_cache1[0]["k"].device != noise.device
                or self.kv_cache1[0]["k"].dtype != noise.dtype):
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
            self._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache[block_index]["is_init"] = False
            # reset kv cache
            for cache in self.kv_cache1:
                cache["global_end_index"].zero_()
                cache["local_end_index"].zero_()
                cache.pop("stream_end", None)

        current_start_frame = 0
        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        # Step 3: Temporal denoising loop
        current_num_frames = self.num_frame_per_block
        for _ in range(num_blocks):
            if profile:
                block_start.record()

            noisy_input = noise[
                :, current_start_frame:current_start_frame + current_num_frames]
            block_args = dict(
                conditional_dict=conditional_dict,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=current_start_frame * self.frame_seq_length,
                history=history,
            )

            # Step 3.1: Spatial denoising loop
            for index, current_timestep in enumerate(self.denoising_step_list):
                # set current timestep
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device,
                    dtype=torch.int64) * current_timestep

                _, denoised_pred = self.generator(
                    noisy_image_or_video=noisy_input, timestep=timestep, **block_args)
                if index < len(self.denoising_step_list) - 1:
                    next_timestep = self.denoising_step_list[index + 1]
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_timestep * torch.ones(
                            [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])

            # Refresh the same block using clean context, with a new historical
            # subset at each attention call, including this refresh.
            context_timestep = torch.ones_like(timestep) * self.args.context_noise
            self.generator(noisy_image_or_video=denoised_pred, timestep=context_timestep, **block_args)

            if on_latent_chunk is None:
                output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred
            else:
                on_latent_chunk(denoised_pred)

            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_time = block_start.elapsed_time(block_end)
                block_times.append(block_time)

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        if on_latent_chunk is not None:
            return None

        if profile:
            # End diffusion timing and synchronize CUDA
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()

        # Step 4: Decode the output
        video = self.vae.decode_to_pixel(output, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)

        if profile:
            # End VAE timing and synchronize CUDA
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output
        else:
            return video

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        kv_cache_size = self.window_frames * self.frame_seq_length
        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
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
