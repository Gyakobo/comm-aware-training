"""Numbers, tables and figures for the ICAIBDAQS paper (paper/icaibdaqs/).

  python3 analysis/paper_icaibdaqs.py [results/icaibdaqs] [paper/icaibdaqs/figures]

Prints every number quoted in the paper and redraws fig_rank_sweep.png and fig_ablation.png.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/icaibdaqs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "paper/icaibdaqs/figures"
ORDER = ["ddp", "psgd_r1", "psgd_r2", "psgd_r4", "psgd_r8", "psgd_r4_nows", "psgd_r4_noef"]
STYLE = {
    "ddp": ("DDP (uncompressed)", "#5A5A5A", "s"),
    "psgd_r1": ("PowerSGD r=1", "#4A98C9", "o"),
    "psgd_r2": ("PowerSGD r=2", "#2171B5", "^"),
    "psgd_r4": ("PowerSGD r=4", "#08519C", "D"),
    "psgd_r8": ("PowerSGD r=8", "#08306B", "v"),
    "psgd_r4_nows": ("r=4, no warm start", "#D55E00", "P"),
    "psgd_r4_noef": ("r=4, no error feedback", "#AA4499", "X"),
}


def load():
    runs = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "*_s[0-9]"))):
        setup = re.sub(r"_s\d+$", "", os.path.basename(d))
        rows = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"))]
        runs.setdefault(setup, []).append({
            "ev": pd.DataFrame([r for r in rows if "val_loss" in r]),
            "s": json.load(open(os.path.join(d, "summary.json"))),
            "c": json.load(open(os.path.join(d, "config.json")))})
    for v in runs.values():
        v.sort(key=lambda r: r["c"]["seed"])
    return runs


def numbers(runs):
    ddp = np.array([r["s"]["final_val_loss"] for r in runs["ddp"]])
    tight, loose = ddp.mean() + 0.02, ddp.mean() + 0.10
    ddp_gb = np.mean([r["s"]["payload_bytes"] for r in runs["ddp"]]) / 1e9
    print(f"targets: tight {tight:.3f}, loose {loose:.3f}")
    for s in ORDER:
        rs = runs[s]
        f = np.array([r["s"]["final_val_loss"] for r in rs])
        gb = np.mean([r["s"]["payload_bytes"] for r in rs]) / 1e9
        c = rs[0]["c"]
        stt = lambda ev, t: next((int(x) for x, y in zip(ev.step, ev.val_loss) if y <= t), None)
        paired = [r["s"]["final_val_loss"] - d["s"]["final_val_loss"] for r, d in zip(rs, runs["ddp"])]
        print(f"{s:13s} final {f.mean():.3f}+-{f.std(ddof=1):.3f}  gap {f.mean()-ddp.mean():+.3f} "
              f"(paired {min(paired):.3f}..{max(paired):.3f})  ppl {np.exp(f.mean()):.2f} "
              f"({100*(np.exp(f.mean())/np.exp(ddp.mean())-1):+.1f}%)  sent {gb:.2f} GB  "
              f"per-step x{c['full_floats_per_step']/c['powersgd_floats_per_step']:.0f}  run x{ddp_gb/gb:.0f}  "
              f"overhead {100*np.mean([r['s']['reduce_time']/r['s']['compute_time'] for r in rs]):.1f}%  "
              f"steps to loose {[stt(r['ev'], loose) for r in rs]}  to tight {[stt(r['ev'], tight) for r in rs]}")
    print("loss at equal data sent (GB per worker, mean of seeds):")
    for gb in (5.6, 10.3, 16.5):
        row = {}
        for s in ORDER[:5]:
            vals = [np.interp(gb, r["ev"].payload_bytes / 1e9, r["ev"].val_loss) for r in runs[s]
                    if r["ev"].payload_bytes.iloc[0] / 1e9 <= gb <= r["ev"].payload_bytes.iloc[-1] / 1e9]
            row[s] = round(float(np.mean(vals)), 3) if len(vals) == len(runs[s]) else None
        print(f"  {gb} GB: {row}")
    lr = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "lr*"))):
        c = json.load(open(os.path.join(d, "config.json")))
        lr[(c["method"], c["lr"])] = json.load(open(os.path.join(d, "summary.json")))["final_val_loss"]
    lr[("powersgd", 0.004)] = runs["psgd_r4"][0]["s"]["final_val_loss"]
    print("learning rate (seed 0):", {f"{m} {v:g}": round(x, 3) for (m, v), x in sorted(lr.items())})


def curves(runs, setup, x):
    n = min(len(r["ev"]) for r in runs[setup])
    Y = np.array([r["ev"].val_loss.values[:n] for r in runs[setup]])
    X = np.array([r["ev"][x].values[:n] for r in runs[setup]], dtype=float).mean(0)
    return (X / 1e9 if x == "payload_bytes" else X), Y


def draw(ax, runs, setup, x):
    X, Y = curves(runs, setup, x)
    label, color, marker = STYLE[setup]
    ax.fill_between(X, Y.min(0), Y.max(0), color=color, alpha=0.25, lw=0)
    ax.plot(X, Y.mean(0), color=color, lw=1.3, marker=marker, markersize=3.5,
            markevery=list(range(9, len(X), 10)), label=label)


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out")


def figures(runs):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
    kstep = FuncFormatter(lambda v, p: "0" if v == 0 else f"{v/1000:g}k")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.06, 2.75), layout="constrained")
    for s in ORDER[:5]:
        draw(a, runs, s, "step"); draw(b, runs, s, "payload_bytes")
    for ax in (a, b):
        ax.set_ylim(1.8, 3.0); ax.set_ylabel("Validation loss"); style_axes(ax)
    a.set_xlim(0, 6150); a.set_xlabel("Training step"); a.xaxis.set_major_formatter(kstep)
    b.set_xscale("log"); b.set_xlim(3.5, 300); b.set_xlabel("Data sent per worker (GB, log scale)")
    b.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200])); b.xaxis.set_minor_formatter(NullFormatter())
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight="bold")
    b.text(0.97, 0.95, "\u2193 lower = better", transform=b.transAxes, ha="right", va="top", fontsize=8, color="#6B6B6B")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=5, handlelength=2.2, columnspacing=1.2)
    fig.savefig(os.path.join(OUT, "fig_rank_sweep.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.7), layout="constrained")
    for s in ["ddp", "psgd_r4", "psgd_r4_nows", "psgd_r4_noef"]:
        draw(ax, runs, s, "step")
    ax.set_ylim(1.8, 4.0); ax.set_xlim(0, 6150); ax.set_xlabel("Training step"); ax.set_ylabel("Validation loss")
    ax.xaxis.set_major_formatter(kstep); style_axes(ax)
    ax.text(0.97, 0.95, "\u2193 lower = better", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#6B6B6B")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, handlelength=2.2, columnspacing=1.0)
    fig.savefig(os.path.join(OUT, "fig_ablation.png")); plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    runs = load()
    numbers(runs)
    os.makedirs(OUT, exist_ok=True)
    figures(runs)
