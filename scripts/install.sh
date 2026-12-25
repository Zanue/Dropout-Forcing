#!/usr/bin/env bash
# Run in an activated Python environment. Set CUDA_WHEEL=cu126 for CUDA 12.6.
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
[[ $# == 0 ]] || fail "Usage: scripts/install.sh [--dry-run]"

CUDA_WHEEL=${CUDA_WHEEL:-cu124}
case "$CUDA_WHEEL" in
    cu124|cu126) ;;
    *) fail "CUDA_WHEEL must be cu124 or cu126" ;;
esac

run "$PYTHON" -c 'import sys
if sys.platform != "linux" or sys.version_info[:2] not in ((3, 10), (3, 11)):
    sys.exit("Activate a Python 3.10 or 3.11 environment on Linux first.")'
run "$PYTHON" -m pip install "setuptools>=70,<81" wheel packaging ninja psutil
run "$PYTHON" -m pip install "torch==2.6.0+$CUDA_WHEEL" "torchvision==0.21.0+$CUDA_WHEEL" \
    --index-url "https://download.pytorch.org/whl/$CUDA_WHEEL"
run "$PYTHON" -m pip install -r requirements.txt
export MAX_JOBS=${MAX_JOBS:-4}
run "$PYTHON" -m pip install --no-build-isolation flash-attn==2.7.4.post1
run "$PYTHON" -m pip check
run "$PYTHON" -c 'import sys, torch
if not torch.cuda.is_available():
    sys.exit("CUDA is unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
if not torch.cuda.is_bf16_supported(including_emulation=False):
    sys.exit("The selected GPU must support native BF16.")
import av, diffusers, flash_attn, omegaconf, torchvision, transformers, wandb
from trainer import ScoreDistillationTrainer
from model import DMD
from pipeline import CausalInferencePipeline, SelfForcingTrainingPipeline
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
from wan.modules.causal_model import CausalWanModel
av.codec.Codec("libx264", "w")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, visible GPUs {torch.cuda.device_count()}")'
