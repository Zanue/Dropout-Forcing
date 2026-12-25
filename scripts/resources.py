"""Share a pinned file list between Hub downloads and launcher preflight."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys
from typing import NamedTuple


class Bundle(NamedTuple):
    repo: str
    revision: str
    directory: str
    files: tuple[str, ...]

    def paths(self):
        return [Path(self.directory, name) for name in self.files]


WAN = Bundle("Wan-AI/Wan2.1-T2V-1.3B", "37ec512624d61f7aa208f7ea8140a131f93afc9a",
             "wan_models/Wan2.1-T2V-1.3B", (
                 "config.json", "diffusion_pytorch_model.safetensors",
                 "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
                 "google/umt5-xxl/special_tokens_map.json", "google/umt5-xxl/spiece.model",
                 "google/umt5-xxl/tokenizer.json", "google/umt5-xxl/tokenizer_config.json",
             ))
# The teacher reuses the 1.3B model's T5 and VAE.
TEACHER = Bundle("Wan-AI/Wan2.1-T2V-14B", "a064a6c71f5be440641209c07bf2a5ce7a2ff5e4",
                 "wan_models/Wan2.1-T2V-14B", (
                     "config.json", "diffusion_pytorch_model.safetensors.index.json",
                     *(f"diffusion_pytorch_model-{i:05d}-of-00006.safetensors" for i in range(1, 7)),
                 ))
SELF_FORCING = ("gdhe17/Self-Forcing", "2f8b779212da279d212c22a509b66ad6552f350e")
ODE = Bundle(*SELF_FORCING, ".", ("checkpoints/ode_init.pt",))
PROMPTS = Bundle(*SELF_FORCING, "prompts", ("vidprom_filtered_extended.txt",))
GROUPS = {"inference": [WAN], "train": [WAN, TEACHER, ODE, PROMPTS]}
DEFAULT_CONFIG = Path("configs/dropout_forcing_dmd.yaml")


def download(argv):
    parser = argparse.ArgumentParser(prog="scripts/download_weights.sh")
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for bundle in GROUPS[args.group]:
        cmd = ["hf", "download", bundle.repo, *bundle.files,
               "--revision", bundle.revision, "--local-dir", bundle.directory]
        if args.dry_run:
            print(shlex.join(cmd))
        else:
            subprocess.run(cmd, check=True)


def preflight(mode, argv):
    # Use the entry points' real parsers so that CLI overrides have the same
    # precedence here and on the workers, even for --name=value arguments.
    if mode == "train":
        from train import parse_args
    else:
        from inference import parse_args
    args = parse_args(argv)
    if Path(args.config_path).resolve() != DEFAULT_CONFIG.resolve():
        return

    paths = WAN.paths()
    if mode == "train":
        from omegaconf import OmegaConf
        config = OmegaConf.load(args.config_path)
        if config.get("real_name") == "Wan2.1-T2V-14B":
            paths.extend(TEACHER.paths())
        if config.get("generator_ckpt"):
            paths.append(Path(config.generator_ckpt))
        paths.append(Path(config.data_path))
    else:
        if not args.checkpoint_path:
            sys.exit("Pass --checkpoint_path PATH to a trained generator checkpoint")
        paths.extend([Path(args.checkpoint_path), Path(args.data_path)])
        if args.extended_prompt_path:
            paths.append(Path(args.extended_prompt_path))

    missing = [path for path in paths if not path.is_file() or not path.stat().st_size]
    if missing:
        available = {p.resolve() for bundle in GROUPS[mode] for p in bundle.paths()}
        lines = ["Missing or empty files:", *(f"  {path}" for path in missing)]
        if any(p.resolve() in available for p in missing):
            lines.append(f"Download the public files with: bash scripts/download_weights.sh {mode}")
        if any(p.resolve() not in available for p in missing):
            lines.append("Check your local checkpoint and prompt paths. Custom files must be provided separately.")
        sys.exit("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download(sys.argv[2:])
    else:
        preflight(sys.argv[1], sys.argv[2:])
