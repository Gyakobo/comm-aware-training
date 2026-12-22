#!/usr/bin/env bash
# Checks that sim.py (K virtual workers on one device) reproduces real 4-process DDP training,
# including PyTorch's PowerSGD hook and its ablations, starting from the same weights and batches.
# Passes if the final weights agree to floating-point summation error.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d)
common="--data synthetic --batch_size 4 --block_size 64 --max_steps 30 --warmup 5 --lr 1e-3
        --weight_decay 0.1 --grad_clip 1.0 --eval_interval 30 --eval_iters 4 --seed 0 --save_model"

run_pair () {  # name, train.py method + flags, sim.py method + flags
  local name=$1 tflags=$2 sflags=$3
  OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 4 train.py $tflags $common \
      --out "$out/$name-real" > "$out/$name-real.log" 2>&1
  local order=""
  [ -f "$out/$name-real/bucket_order.json" ] && order="--bucket_order $out/$name-real/bucket_order.json"
  OMP_NUM_THREADS=4 python3 sim.py $sflags $common --workers 4 --device cpu $order \
      --out "$out/$name-sim" > "$out/$name-sim.log" 2>&1
  python3 - "$out/$name-real/model.pt" "$out/$name-sim/model.pt" "$name" <<'PY'
import sys, torch
a, b, name = torch.load(sys.argv[1]), torch.load(sys.argv[2]), sys.argv[3]
diff = max((a[k] - b[k]).abs().max().item() for k in a)
scale = max(a[k].abs().max().item() for k in a)
ok = diff <= 1e-4 * scale
print(f"{name:22s} max|real-sim| = {diff:.2e} (weights up to {scale:.2f})  {'ok' if ok else 'MISMATCH'}")
sys.exit(0 if ok else 1)
PY
}

run_pair ddp            "--method ddp_overlap"                                   "--method ddp"
run_pair powersgd_r4    "--method powersgd --powersgd_rank 4"                    "--method powersgd --rank 4"
run_pair powersgd_r1    "--method powersgd --powersgd_rank 1"                    "--method powersgd --rank 1"
run_pair no_warm_start  "--method powersgd --powersgd_rank 4 --powersgd_no_warm_start" "--method powersgd --rank 4 --no_warm_start"
run_pair no_error_fb    "--method powersgd --powersgd_rank 4 --powersgd_no_error_feedback" "--method powersgd --rank 4 --no_error_feedback"
echo "simulator matches real training"
