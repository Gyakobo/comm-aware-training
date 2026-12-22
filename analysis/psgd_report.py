"""Results table and figures for the ICAIBDAQS PowerSGD study.

  python3 analysis/psgd_report.py runs/icaibdaqs

Targets are fixed from the DDP baseline before the other runs are looked at:
  tight = mean DDP final val loss + 0.02,  loose = mean DDP final val loss + 0.10
Steps-to-target is the first evaluation step at or below the target (None if never reached).
Writes results.csv, fig_loss_vs_step.png and fig_loss_vs_bytes.png into the runs folder.
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

LABELS = {"ddp": "DDP", "psgd_r1": "PowerSGD r1", "psgd_r2": "PowerSGD r2", "psgd_r4": "PowerSGD r4",
          "psgd_r8": "PowerSGD r8", "psgd_r4_nows": "r4, no warm start", "psgd_r4_noef": "r4, no error feedback"}


def load(root):
    runs = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(root, "*_s[0-9]*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        setup = re.sub(r"_s\d+$", "", os.path.basename(d))
        if setup not in LABELS:
            continue
        rows = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"))]
        ev = [r for r in rows if "val_loss" in r]
        runs[setup].append({"ev": ev, "summary": json.load(open(os.path.join(d, "summary.json"))),
                            "config": json.load(open(os.path.join(d, "config.json")))})
    return runs


def steps_to(ev, target):
    return next((r["step"] for r in ev if r["val_loss"] <= target), None)


def main(root):
    runs = load(root)
    if "ddp" not in runs:
        sys.exit("need the DDP runs first")
    ddp_final = np.mean([r["summary"]["final_val_loss"] for r in runs["ddp"]])
    targets = {"tight": ddp_final + 0.02, "loose": ddp_final + 0.10}
    full = runs["ddp"][0]["config"]["full_floats_per_step"]
    rows = []
    for setup in LABELS:
        if setup not in runs:
            continue
        rs = runs[setup]
        finals = np.array([r["summary"]["final_val_loss"] for r in rs])
        cfg = rs[0]["config"]
        ratio = full / cfg["powersgd_floats_per_step"]
        row = {"setup": LABELS[setup], "seeds": len(rs),
               "final_val_mean": round(float(finals.mean()), 4),
               "final_val_sd": round(float(finals.std(ddof=1)), 4) if len(rs) > 1 else None,
               "compression_x": round(float(ratio), 1),
               "GB_per_worker": round(float(np.mean([r["summary"]["payload_bytes"] for r in rs]) ) / 1e9, 3),
               "reduce_over_compute_%": round(float(100 * np.mean([r["summary"]["reduce_time"] / r["summary"]["compute_time"] for r in rs])), 1)}
        for k, t in targets.items():
            s = [steps_to(r["ev"], t) for r in rs]
            row[f"steps_to_{k}"] = "/".join("-" if v is None else str(v) for v in s)
        rows.append(row)
    with open(os.path.join(root, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"targets: tight {targets['tight']:.4f}, loose {targets['loose']:.4f} (DDP final {ddp_final:.4f})")
    for r in rows:
        print(r)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for xkey, xlabel, fname, logx in (("step", "Step", "fig_loss_vs_step.png", False),
                                      ("payload_bytes", "Data sent per worker (GB)", "fig_loss_vs_bytes.png", True)):
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for setup in LABELS:
            if setup not in runs:
                continue
            steps = [e["step"] for e in runs[setup][0]["ev"]]
            n = min(len(r["ev"]) for r in runs[setup])
            ys = np.array([[e["val_loss"] for e in r["ev"][:n]] for r in runs[setup]])
            xs = np.array([e[xkey] for e in runs[setup][0]["ev"][:n]], dtype=float)
            if xkey == "payload_bytes":
                xs = xs / 1e9
            m = ys.mean(0)
            ax.plot(xs, m, label=LABELS[setup], lw=1.4)
            if len(ys) > 1:
                ax.fill_between(xs, ys.min(0), ys.max(0), alpha=0.15, lw=0)
        ax.set_xlabel(xlabel); ax.set_ylabel("Validation loss")
        if logx:
            from matplotlib.ticker import FormatStrFormatter, NullFormatter
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        lo = min(min(e["val_loss"] for e in r["ev"]) for rs in runs.values() for r in rs)
        ax.set_ylim(lo - 0.05, lo + 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(root, fname), dpi=200)
        plt.close(fig)
    print("wrote results.csv and figures to", root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/icaibdaqs")
