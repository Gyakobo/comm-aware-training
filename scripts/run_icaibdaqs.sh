#!/usr/bin/env bash
# ICAIBDAQS study: PowerSGD with AdamW on a small LM, 4 simulated workers on one GPU.
#   bash scripts/run_icaibdaqs.sh pilot   # ~50 steps, prints time per step: use it to pick STEPS
#   bash scripts/run_icaibdaqs.sh lr      # 3-point learning-rate sweep on the DDP baseline
#   LR=1e-3 bash scripts/run_icaibdaqs.sh main   # 7 setups x 3 seeds = 21 runs
# Long runs: nohup bash scripts/run_icaibdaqs.sh main > main.log 2>&1 &
# Finished runs (summary.json present) are skipped, so re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=${STEPS:-3000}
LR=${LR:-1e-3}
MODEL=${MODEL:-s10}
DATA=${DATA:-data/tinystories}
OUT=${OUT:-runs/icaibdaqs}
base="--model $MODEL --data $DATA --workers 4 --batch_size 16 --block_size 256 --warmup 100
      --eval_interval 100 --eval_iters 50 --max_steps $STEPS"

run () {  # name, flags
  local d="$OUT/$1"
  if [ -f "$d/summary.json" ]; then echo "skip $1"; return; fi
  echo "=== $1"
  python3 sim.py $base $2 --out "$d"
}

case "${1:-}" in
  pilot)
    python3 sim.py $base --method ddp --lr "$LR" --max_steps 50 --eval_interval 50 --eval_iters 5 --out "$OUT/_pilot_ddp"
    python3 sim.py $base --method powersgd --rank 4 --lr "$LR" --max_steps 150 --eval_interval 150 --eval_iters 5 --out "$OUT/_pilot_psgd"
    python3 - "$OUT" "$STEPS" <<'PY'
import json, sys
out, steps = sys.argv[1], int(sys.argv[2])
for name, n in (("_pilot_ddp", 50), ("_pilot_psgd", 150)):
    s = json.load(open(f"{out}/{name}/summary.json"))
    per = (s["compute_time"] * 4 + s["reduce_time"] * 4) / n   # all 4 virtual workers run on this GPU
    print(f"{name}: {per:.3f} s/step on this GPU -> {per*steps/60:.0f} min per {steps}-step run (plus eval)")
PY
    rm -rf "$OUT"/_pilot_* ;;
  lr)
    for lr in 5e-4 1e-3 2e-3; do run "lr_ddp_$lr" "--method ddp --lr $lr --seed 0"; done ;;
  main)
    for seed in 0 1 2; do
      run "ddp_s$seed"          "--method ddp --lr $LR --seed $seed"
      for r in 1 2 4 8; do
        run "psgd_r${r}_s$seed" "--method powersgd --rank $r --lr $LR --seed $seed"
      done
      run "psgd_r4_nows_s$seed" "--method powersgd --rank 4 --no_warm_start --lr $LR --seed $seed"
      run "psgd_r4_noef_s$seed" "--method powersgd --rank 4 --no_error_feedback --lr $LR --seed $seed"
    done ;;
  *) echo "usage: $0 pilot|lr|main"; exit 1 ;;
esac
