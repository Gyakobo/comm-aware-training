"""Predict step time from measured compute + measured network, and compare with what happened.

N workers, one-way latency a (s), bandwidth B (bytes/s), P = n_params * 4 bytes:
    ring all-reduce of P :  T_ar = 2(N-1)*a + 2(N-1)/N * P/B
    ring all-gather of S :  T_ag = (N-1)*a + (N-1) * S/B
Per training step (t_c = measured compute, t_z = measured top-k selection/scatter):
    ddp     t_c + T_ar                          (no overlap: train.py all-reduces after backward)
    topk    t_c + t_z + 2*T_ag(k*4 bytes)       (values and indices gathered separately)
    diloco  t_c + T_ar / H
ddp_overlap and powersgd overlap communication with backward, so they have no separate
compute time to predict from; they are left out here and compared on time-to-target instead.
Gaps between measured and predicted (TCP on long links, jitter, stragglers) are a result, not noise.

    python cluster.py measure --label cross-region      # writes netconds/cross-region.json
    python analysis/cost_model.py runs/* --netconds netconds
"""
import argparse
import csv
import glob
import json
import os


def links(netconds_dir):
    """label -> (bandwidth bytes/s, one-way latency s): slowest pair's bandwidth, mean RTT / 2."""
    out = {}
    for f in glob.glob(os.path.join(netconds_dir, "*.json")):
        d = json.load(open(f))
        bw = min(p["mbps"] for p in d["pairs"]) * 1e6 / 8
        lat = sum(p["rtt_ms_avg"] for p in d["pairs"]) / len(d["pairs"]) / 2e3
        out[d["label"]] = (bw, lat)
    return out


def predict(cfg, s, bw, lat):
    N, steps = cfg["world"], s["steps"]
    t_c = s["compute_time"] / steps
    P = cfg["n_params"] * 4
    t_ar = 2 * (N - 1) * lat + 2 * (N - 1) / N * P / bw
    if cfg["method"] == "ddp":
        return t_c + t_ar
    if cfg["method"] == "diloco":
        return t_c + t_ar / cfg["H"]
    k = max(1, int(cfg["topk_ratio"] * cfg["n_params"]))
    t_ag = (N - 1) * lat + (N - 1) * k * 4 / bw
    return t_c + s["compress_time"] / steps + 2 * t_ag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--netconds", default="netconds")
    p.add_argument("--out", default="cost_model.csv")
    a = p.parse_args()
    nets = links(a.netconds)
    rows = []
    for d in a.runs or sorted(glob.glob("runs/*")):
        try:
            cfg = json.load(open(os.path.join(d, "config.json")))
            s = json.load(open(os.path.join(d, "summary_rank0.json")))
        except OSError:
            continue
        if cfg["method"] in ("ddp_overlap", "powersgd"):
            continue
        if cfg["condition"] not in nets:
            print(f"no netconds/{cfg['condition']}.json; skipping {d}")
            continue
        bw, lat = nets[cfg["condition"]]
        pred, meas = predict(cfg, s, bw, lat), s["train_time"] / s["steps"]
        rows.append(dict(run=os.path.basename(d.rstrip("/")), condition=cfg["condition"],
                         method=cfg["method"], model=cfg["model"], bw_Mbps=round(bw * 8 / 1e6, 1),
                         one_way_ms=round(lat * 1e3, 2), measured_step_s=round(meas, 4),
                         predicted_step_s=round(pred, 4), error_pct=round(100 * (meas - pred) / pred, 1)))
    if not rows:
        raise SystemExit("nothing to compare")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['run']:40s} measured {r['measured_step_s']:.4f}s  predicted {r['predicted_step_s']:.4f}s  "
              f"({r['error_pct']:+.1f}%)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
