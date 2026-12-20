"""One row per run: time to target, final val loss, bytes, share of time on the network.

  python analysis/summarize.py runs/*
"""
import glob
import json
import os
import sys

rows = []
for d in sys.argv[1:] or sorted(glob.glob("runs/*")):
    cfg_p, s_p = os.path.join(d, "config.json"), os.path.join(d, "summary_rank0.json")
    if not (os.path.exists(cfg_p) and os.path.exists(s_p)):
        continue
    cfg, s = json.load(open(cfg_p)), json.load(open(s_p))
    evals = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl")) if "val_loss" in l]
    hit = s["target_reached"]
    rows.append({
        "run": os.path.basename(d.rstrip("/")),
        "method": s["method"],
        "steps": s["steps"],
        "time_s": round(s["train_time"], 1),
        "comm_%": round(100 * s["comm_time"] / max(s["train_time"], 1e-9), 1) if s["comm_time"] is not None else "ovl",
        "GB_sent": round(s["bytes_sent_est"] / 1e9, 3),
        "nic_tx_GB": round(s["nic_tx_bytes"] / 1e9, 3) if s["nic_tx_bytes"] else "",
        "final_val": round(evals[-1]["val_loss"], 4) if evals else "",
        "t_target_s": round(hit["train_time"], 1) if hit else "",
    })

if not rows:
    sys.exit("no finished runs found")
cols = list(rows[0])
w = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
print("  ".join(c.ljust(w[c]) for c in cols))
for r in rows:
    print("  ".join(str(r[c]).ljust(w[c]) for c in cols))
