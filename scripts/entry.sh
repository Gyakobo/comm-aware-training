#!/usr/bin/env bash
# Container / VM entrypoint: shape this worker's NIC, then join the torchrun job.
set -euo pipefail
IFACE=${NET_IFACE:-eth0}
bash scripts/shape.sh "$IFACE" "${NET_DELAY_MS:-0}" "${NET_RATE_MBIT:-0}"
# shellcheck disable=SC2086
exec torchrun --nnodes="${WORLD_SIZE:-4}" --nproc_per_node=1 --node_rank="$NODE_RANK" \
  --master_addr="${MASTER_ADDR:-worker0}" --master_port="${MASTER_PORT:-29500}" \
  train.py --iface "$IFACE" ${TRAIN_ARGS:-}
