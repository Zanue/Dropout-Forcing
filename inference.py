"""Generate videos on one GPU or shard prompts across torchrun workers."""
import argparse
import os
from pathlib import Path
import re

import torch

from utils.video_output import DURATIONS, cached_decoder, mp4_writer, video_lengths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", required=True, help="Inference YAML")
    parser.add_argument("--checkpoint_path", help="Generator checkpoint file (required for Dropout Forcing)")
    parser.add_argument("--data_path", required=True, help="One text prompt per line")
    parser.add_argument("--extended_prompt_path", help="Optional expanded prompts, one per input line")
    parser.add_argument("--output_folder", required=True)
    lengths = parser.add_mutually_exclusive_group()
    lengths.add_argument("--duration", type=int, choices=DURATIONS,
                         help="Exact duration in seconds at 16 fps (Dropout Forcing default: 5)")
    lengths.add_argument("--num_output_frames", type=int,
                         help="Latent frame count, including any initial image. No decoded frames are trimmed.")
    parser.add_argument("--inference_keep_ratio", type=float,
                        help="Fraction of non-sink history to read per head, in (0, 1]")
    parser.add_argument("--use_ema", action="store_true", help="Load generator_ema instead of generator")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=1, help="Videos per prompt, processed sequentially")
    parser.add_argument("--save_with_index", action="store_true", help="Omit prompt text from file names")
    args = parser.parse_args(argv)
    if args.num_samples < 1:
        parser.error("--num_samples must be positive")
    if args.inference_keep_ratio is not None and not 0 < args.inference_keep_ratio <= 1:
        parser.error("--inference_keep_ratio must be in (0, 1]")
    if args.use_ema and not args.checkpoint_path:
        parser.error("--use_ema requires --checkpoint_path")
    return args


def load_generator(generator, checkpoint_path, use_ema):
    key = "generator_ema" if use_ema else "generator"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if key not in checkpoint:
        hint = " Remove --use_ema for an early training checkpoint." if use_ema else ""
        raise ValueError(f"{checkpoint_path} has no '{key}' weights.{hint}")
    generator.load_state_dict(checkpoint[key], strict=True)
    print(f"Loaded {key} from {checkpoint_path}")


def load_dataset(args):
    from utils.dataset import TextDataset

    return TextDataset(args.data_path, extended_prompt_path=args.extended_prompt_path)


def output_path(args, prompt, index, sample):
    model = "ema" if args.use_ema else "regular"
    # The global index also disambiguates identical prompts on different GPUs.
    name = f"{index}-{sample}_{model}"
    if not args.save_with_index:
        name += "_" + re.sub(r"[^\w.-]+", "_", prompt[:48])
    return Path(args.output_folder) / f"{name}.mp4"


def prompt_shard(count):
    """Shard by global rank, without dropping or duplicating tail prompts."""
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    return range(rank, count, world_size)


@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    from omegaconf import OmegaConf
    from tqdm import tqdm
    from utils.misc import set_seed

    config = OmegaConf.load(args.config_path)
    if args.inference_keep_ratio is not None:
        config.inference_keep_ratio = args.inference_keep_ratio
    if not 0 < config.inference_keep_ratio <= 1:
        raise ValueError("inference_keep_ratio must be in (0, 1]")
    if not args.checkpoint_path:
        raise ValueError("Provide --checkpoint_path pointing to a trained generator checkpoint")
    if args.duration is None and args.num_output_frames is None:
        args.duration = 5
    if not Path(args.checkpoint_path).is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint_path}")

    latent_count, frame_count = video_lengths(args.duration, args.num_output_frames)
    if latent_count % 3:
        raise ValueError("Dropout Forcing requires --num_output_frames divisible by 3")

    # Inference is independent across prompts. No process group, sampler
    # padding, or collective calls are needed, even for uneven shard sizes.
    dataset = load_dataset(args)
    if len(dataset) == 0:
        raise ValueError(f"No prompts found in {args.data_path}")
    indices = prompt_shard(len(dataset))
    rank, world_size = indices.start, indices.step
    if not indices:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Wan inference requires an NVIDIA GPU and CUDA-enabled PyTorch")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)

    from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
    from pipeline import CausalInferencePipeline

    low_memory = get_cuda_free_memory_gb(device) < 40
    pipeline = CausalInferencePipeline(config, device=device)
    load_generator(pipeline.generator, args.checkpoint_path, args.use_ema)
    pipeline.eval().to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    else:
        pipeline.text_encoder.to(device)
    pipeline.generator.to(device)
    pipeline.vae.to(device)

    Path(args.output_folder).mkdir(parents=True, exist_ok=True)
    print(f"Rank {rank}/{world_size}: {len(indices)} prompts, {latent_count} latent frames, "
          f"{frame_count} output frames per video")
    for index in tqdm(indices, disable=rank != 0):
        item = dataset[index]
        prompt = item["prompts"]
        text = item.get("extended_prompts", prompt)
        for sample in range(args.num_samples):
            # A sample's seed is independent of worker assignment and of the
            # historical subset size. Only the private generator samples KV.
            seed = (args.seed + index + sample * len(dataset)) % (2 ** 32)
            set_seed(seed)
            noise = torch.randn(
                [1, latent_count, 16, 60, 104], device=device, dtype=torch.bfloat16)
            path = output_path(args, prompt, index, sample)
            kv_generator = torch.Generator(device=device).manual_seed(seed ^ 0x80000000)
            with mp4_writer(path, frame_count) as write, cached_decoder(pipeline.vae, write) as decode:
                pipeline.inference(noise, [text], low_memory=low_memory,
                                   kv_generator=kv_generator, on_latent_chunk=decode)


if __name__ == "__main__":
    main()
