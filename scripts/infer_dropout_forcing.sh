#!/usr/bin/env bash
# Set CUDA_VISIBLE_DEVICES to select GPUs and NPROC_PER_NODE to shard prompts.
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
CONFIG_PATH=${CONFIG_PATH:-configs/dropout_forcing_dmd.yaml}
if [[ $# == 0 && $CONFIG_PATH == configs/dropout_forcing_dmd.yaml ]]; then
    fail "Pass --checkpoint_path PATH to a trained generator checkpoint"
fi
args=(--config_path "$CONFIG_PATH" --data_path prompts/example.txt
      --output_folder videos/dropout_forcing --seed 0 --save_with_index "$@")
preflight inference "${args[@]}"
check_positive_int NPROC_PER_NODE "$NPROC_PER_NODE"

launcher=("$PYTHON")
if (( NPROC_PER_NODE > 1 )); then
    launcher+=(-m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE")
fi
run "${launcher[@]}" inference.py "${args[@]}"
