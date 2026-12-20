#!/usr/bin/env bash
# Smoke test on one machine, no GPU: 4 processes over gloo, every method, synthetic data.
# Checks that training runs, loss drops, and all ranks hold identical weights at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d)
for m in ddp ddp_overlap powersgd topk diloco; do
  OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 4 train.py --method "$m" --data synthetic \
    --batch_size 4 --block_size 64 --max_steps 40 --warmup 5 --eval_interval 20 --eval_iters 4 --H 10 \
    --out "$out/$m" 2>&1 | grep -E "^step"
  python3 - "$out/$m" <<'PY'
import json, sys
d = sys.argv[1]
ev = [json.loads(l) for l in open(f"{d}/metrics.jsonl") if "val_loss" in l]
assert ev[-1]["val_loss"] < ev[0]["val_loss"], "loss did not drop"
sums = [json.load(open(f"{d}/summary_rank{r}.json"))["param_checksum"] for r in range(4)]
assert len(set(sums)) == 1, f"ranks out of sync: {sums}"
print("  ok")
PY
done
python3 analysis/summarize.py "$out"/*
echo "all tests passed"
