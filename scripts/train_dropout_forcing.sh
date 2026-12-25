#!/usr/bin/env bash
# One torchrun launcher per node. All nodes must share the same MASTER_ADDR and MASTER_PORT.
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
NNODES=${NNODES:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
CONFIG_PATH=${CONFIG_PATH:-configs/dropout_forcing_dmd.yaml}
LOGDIR=${LOGDIR:-logs/dropout_forcing_dmd}
args=(--config_path "$CONFIG_PATH" --logdir "$LOGDIR" --disable-wandb "$@")
preflight train "${args[@]}"
check_positive_int NNODES "$NNODES"
check_positive_int NPROC_PER_NODE "$NPROC_PER_NODE"

launcher=("$PYTHON" -m torch.distributed.run --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE")
if [[ $NNODES == 1 ]]; then
    launcher+=(--standalone)
else
    [[ -n ${MASTER_ADDR:-} ]] || fail "Set MASTER_ADDR to the address of node 0"
    [[ ${NODE_RANK:-} =~ ^(0|[1-9][0-9]*)$ ]] && (( NODE_RANK < NNODES )) || \
        fail "Set NODE_RANK to a unique integer from 0 to $((NNODES - 1))"
    MASTER_PORT=${MASTER_PORT:-29500}
    check_positive_int MASTER_PORT "$MASTER_PORT"
    (( MASTER_PORT <= 65535 )) || fail "MASTER_PORT must be at most 65535"
    launcher+=(--node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
fi
run "${launcher[@]}" train.py "${args[@]}"
