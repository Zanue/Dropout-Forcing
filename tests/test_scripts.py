"""Exercise the public launchers without contacting the Hub or starting CUDA."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.resources import preflight


ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def dry_run(self, name, *args, expect_error=False, **settings):
        result = subprocess.run(
            [str(ROOT / "scripts" / f"{name}.sh"), "--dry-run", *args],
            cwd=ROOT / "tests",
            env={"PATH": os.environ["PATH"], **settings},
            capture_output=True,
            text=True,
        )
        if expect_error:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return [shlex.split(line) for line in result.stdout.splitlines()]

    def test_install_order(self):
        commands = self.dry_run("install", CUDA_WHEEL="cu126")
        torch = next(i for i, cmd in enumerate(commands) if "torch==2.6.0+cu126" in cmd)
        flash = next(i for i, cmd in enumerate(commands) if "--no-build-isolation" in cmd)
        self.assertLess(torch, flash)
        self.assertIn("torchvision==0.21.0+cu126", commands[torch])
        self.assertIn("torch.cuda.is_bf16_supported", commands[-1][-1])
        self.assertIn("CausalWanModel", commands[-1][-1])

    def test_download_groups(self):
        base, = self.dry_run("download_weights", "inference")
        self.assertIn("google/umt5-xxl/tokenizer.json", base)
        shared, teacher, init, prompts = self.dry_run("download_weights", "train")
        self.assertEqual(base, shared)
        self.assertIn("diffusion_pytorch_model.safetensors.index.json", teacher)
        self.assertEqual(sum(s.endswith(".safetensors") for s in teacher), 6)
        self.assertNotIn("Wan2.1_VAE.pth", teacher)
        self.assertIn("checkpoints/ode_init.pt", init)
        self.assertIn("vidprom_filtered_extended.txt", prompts)
        self.assertEqual(prompts[-1], "prompts")
        self.dry_run("download_weights", "typo", expect_error=True)

    def test_train_single_and_multi_node(self):
        single, = self.dry_run("train_dropout_forcing", "--max_steps", "1")
        self.assertIn("--standalone", single)
        self.assertIn("--nproc_per_node=8", single)
        self.assertEqual(single[-2:], ["--max_steps", "1"])
        settings = dict(NNODES="8", MASTER_ADDR="host0", NODE_RANK="7")
        multi, = self.dry_run("train_dropout_forcing", **settings)
        self.assertNotIn("--standalone", multi)
        self.assertIn("--nnodes=8", multi)
        self.assertIn("--node_rank=7", multi)
        self.assertIn("--master_addr=host0", multi)
        settings["NODE_RANK"] = "8"
        self.assertIn("NODE_RANK", self.dry_run("train_dropout_forcing", expect_error=True, **settings))

    def test_inference_argument_forwarding(self):
        args = ("--checkpoint_path", "logs/my run/model.pt", "--duration", "60", "--use_ema")
        single, = self.dry_run("infer_dropout_forcing", *args)
        self.assertEqual(single[:2], ["python", "inference.py"])
        self.assertEqual(single[-len(args):], list(args))
        self.assertIn("prompts/example.txt", single)
        multi, = self.dry_run("infer_dropout_forcing", *args, NPROC_PER_NODE="2")
        self.assertIn("--nproc_per_node=2", multi)
        self.assertIn("--checkpoint_path", self.dry_run("infer_dropout_forcing", expect_error=True))

    def test_help_does_not_launch_workers(self):
        for script in ("train", "infer"):
            result = subprocess.run(
                [str(ROOT / "scripts" / f"{script}_dropout_forcing.sh"), "--help"],
                env={"PATH": os.environ["PATH"], "PYTHON": sys.executable, "NNODES": "8"},
                capture_output=True, text=True, check=True,
            )
            self.assertIn("usage:", result.stdout)

    def test_train_preflight_reports_every_shard(self):
        args = ["--config_path", "configs/dropout_forcing_dmd.yaml"]
        with patch.object(Path, "is_file", return_value=False), self.assertRaises(SystemExit) as error:
            preflight("train", args)
        message = str(error.exception)
        self.assertIn("download_weights.sh train", message)
        self.assertEqual(message.count("-of-00006.safetensors"), 6)
        self.assertIn("checkpoints/ode_init.pt", message)
        self.assertIn("prompts/vidprom_filtered_extended.txt", message)
        preflight("train", args + ["--config_path=custom.yaml"])

    def test_inference_preflight_uses_overrides(self):
        args = ["--config_path", "configs/dropout_forcing_dmd.yaml",
                "--data_path", "prompts/example.txt", "--data_path=other.txt",
                "--output_folder", "videos", "--checkpoint_path", "logs/my run/model.pt"]
        with patch.object(Path, "is_file", return_value=False), self.assertRaises(SystemExit) as error:
            preflight("inference", args)
        message = str(error.exception)
        self.assertIn("download_weights.sh inference", message)
        self.assertIn("logs/my run/model.pt", message)
        self.assertIn("other.txt", message)
        self.assertNotIn("example.txt", message)
        self.assertNotIn("14B", message)
        preflight("inference", args + ["--config_path", "custom.yaml"])


if __name__ == "__main__":
    unittest.main()
