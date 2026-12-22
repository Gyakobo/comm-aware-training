"""Single-GPU simulation of K data-parallel workers, for convergence studies.

Each step, every virtual worker draws its own batch and computes its own gradient on the same
model; the gradients are then combined exactly as the distributed method would combine them.
The arithmetic is the same as K real workers (up to floating-point summation order), so loss
curves and bytes sent are real measurements. Wall-clock numbers here are single-GPU compute
times, NOT network times: nothing in this script crosses a network.

Methods
  ddp       : mean of the K gradients (synchronous data parallel)
  powersgd  : PowerSGD (Vogels et al., 2019) as implemented by PyTorch's DDP powerSGD_hook:
              rank-r power iteration with warm start and error feedback, vector/small tensors
              sent uncompressed, plain averaging for the first --powersgd_start steps.
              --no_warm_start and --no_error_feedback give the two ablations.

AdamW is applied to the combined gradient (the original paper used SGD with momentum).
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
from torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook import _orthogonalize

from model import GPT, GPTConfig, PRESETS
from train import Batches


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["ddp", "powersgd"], required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", choices=list(PRESETS), default="s10")
    p.add_argument("--data", default="data/tinystories", help="folder with train.bin/val.bin, or 'synthetic'")
    p.add_argument("--batch_size", type=int, default=16, help="per worker")
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--max_steps", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=4, help="PowerSGD matrix approximation rank")
    p.add_argument("--powersgd_start", type=int, default=None, help="default: --warmup")
    p.add_argument("--no_warm_start", action="store_true")
    p.add_argument("--no_error_feedback", action="store_true")
    p.add_argument("--min_compression_rate", type=float, default=2.0)
    p.add_argument("--psgd_seed", type=int, default=0, help="seed of PowerSGD's Q initialisation (PyTorch default 0)")
    p.add_argument("--bucket_order", default=None,
                   help="JSON list of buckets (lists of parameter names) recorded from a real DDP run; "
                        "used to reproduce PyTorch's random Q initialisation exactly in tests")
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.powersgd_start is None:
        a.powersgd_start = max(2, a.warmup)
    return a


def lr_at(step, a):  # identical to train.py
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    prog = (step - a.warmup) / max(1, a.max_steps - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


class DDPMean:
    def __init__(self, params, K):
        self.K = K
        self.full_floats = sum(p.numel() for p in params)
        self.last_floats = 0

    def reduce(self, G):  # G[w][i] -> list of averaged tensors
        self.last_floats = self.full_floats
        return [torch.stack([g[i] for g in G]).mean(0) for i in range(len(G[0]))]


class PowerSGD:
    """Mirror of torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook, across K virtual workers."""

    def __init__(self, params, names, K, rank, start, warm_start, error_feedback, min_rate, seed, buckets=None):
        self.K, self.rank, self.start = K, rank, start
        self.warm_start, self.ef, self.min_rate = warm_start, error_feedback, min_rate
        self.rng = np.random.RandomState(seed)
        self.it = 0
        self.params = params
        idx = {n: i for i, n in enumerate(names)}
        # Default: one bucket in reverse parameter order (DDP fills buckets roughly in reverse).
        self.buckets = [[idx[n] for n in b] for b in buckets] if buckets else [list(range(len(params)))[::-1]]
        assert sorted(i for b in self.buckets for i in b) == list(range(len(params)))
        self.compress = {}
        for i, p in enumerate(params):
            n = p.shape[0]
            m = p.numel() // n
            r = min(n, m, rank)
            self.compress[i] = (n + m) * r * min_rate < n * m  # PyTorch's _should_compress
        self.full_floats = sum(p.numel() for p in params)
        self.psgd_floats = sum(
            (p.shape[0] + p.numel() // p.shape[0]) * min(p.shape[0], p.numel() // p.shape[0], rank)
            if self.compress[i] else p.numel() for i, p in enumerate(params))
        self.err = None  # err[w][i]
        self.Q = {}      # i -> (1, m, r)
        self.last_floats = 0

    def reduce(self, G):
        K, nt = self.K, len(G[0])
        if self.it < self.start:
            self.it += 1
            self.last_floats = self.full_floats
            return [torch.stack([g[i] for g in G]).mean(0) for i in range(nt)]

        if self.ef:
            if self.err is None:
                self.err = [[torch.zeros_like(t) for t in g] for g in G]
            else:
                G = [[t + e for t, e in zip(g, ew)] for g, ew in zip(G, self.err)]
        out = [None] * nt
        for bucket in self.buckets:
            comp = [i for i in bucket if self.compress[i]]
            for i in bucket:
                if not self.compress[i]:
                    out[i] = torch.stack([g[i] for g in G]).mean(0)
            # PyTorch groups same-shape tensors (first-seen order) and walks the groups in order.
            groups = defaultdict(list)
            for i in comp:
                groups[tuple(G[0][i].view(G[0][i].shape[0], -1).shape)].append(i)
            order = [i for ids in groups.values() for i in ids]
            need_random = (not self.warm_start) or any(i not in self.Q for i in order)
            if need_random:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(self.rng.randint(1_000_000_000))
                    for i in order:
                        n, m = G[0][i].view(G[0][i].shape[0], -1).shape
                        r = min(n, m, self.rank)
                        q = torch.randn(1, m, r, device="cpu", dtype=G[0][i].dtype).to(G[0][i].device)
                        _orthogonalize(q, 0)
                        self.Q[i] = q
            else:
                for i in order:
                    _orthogonalize(self.Q[i], 0)
            for i in order:
                Ms = [g[i].view(1, g[i].shape[0], -1) for g in G]
                P = sum(torch.bmm(M, self.Q[i]) for M in Ms)          # all-reduce sum (not divided)
                _orthogonalize(P, 0)
                Q = sum(torch.bmm(M.transpose(1, 2), P) for M in Ms) / K  # all-reduce mean
                self.Q[i] = Q
                out[i] = torch.bmm(P, Q.transpose(1, 2)).view_as(G[0][i])
        if self.ef:
            self.err = [[t - o for t, o in zip(g, out)] for g in G]
        if not self.warm_start:
            self.Q = {}
        self.it += 1
        self.last_floats = self.psgd_floats
        return out


@torch.no_grad()
def evaluate(model, val, iters):
    model.eval()
    losses = [model(*val.get())[1].item() for _ in range(iters)]
    model.train()
    return float(np.mean(losses))


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    torch.manual_seed(a.seed)
    model = GPT(GPTConfig(block_size=a.block_size, **PRESETS[a.model])).to(dev)
    names, params = zip(*model.named_parameters())
    names, params = list(names), list(params)
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(model.optim_groups(a.weight_decay), lr=a.lr, betas=(0.9, 0.95), fused=cuda)

    K = a.workers
    trains = [Batches(a.data, "train", a.block_size, a.batch_size, a.seed * 1000 + w, dev) for w in range(K)]
    val = Batches(a.data, "val", a.block_size, a.batch_size, 999_999, dev)

    if a.method == "ddp":
        red = DDPMean(params, K)
    else:
        buckets = json.load(open(a.bucket_order)) if a.bucket_order else None
        red = PowerSGD(params, names, K, a.rank, a.powersgd_start, not a.no_warm_start,
                       not a.no_error_feedback, a.min_compression_rate, a.psgd_seed, buckets)

    cfg = {**vars(a), "n_params": n_params, "device": str(dev), "simulated": True,
           "full_floats_per_step": red.full_floats,
           "powersgd_floats_per_step": getattr(red, "psgd_floats", red.full_floats)}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "metrics.jsonl"), "w")

    tokens_per_step = K * a.batch_size * a.block_size
    sent_floats = 0  # payload each worker contributes (before the ring all-reduce factor)
    compute_t = reduce_t = 0.0
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    for step in range(a.max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        sync(); t0 = time.perf_counter()
        G, losses = [], []
        for w in range(K):
            x, y = trains[w].get()
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=False)
            loss.backward()
            G.append([p.grad.detach().clone() for p in params])
            losses.append(loss.item())
        sync(); t1 = time.perf_counter()
        avg = red.reduce(G)
        sync(); t2 = time.perf_counter()
        for p, gr in zip(params, avg):
            p.grad.copy_(gr)
        torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
        opt.step()
        sync(); t3 = time.perf_counter()
        compute_t += (t1 - t0) / K + (t3 - t2)   # one worker's forward/backward + optimizer step
        reduce_t += (t2 - t1) / K                # one worker's share of encode/decode work
        sent_floats += red.last_floats

        last = step + 1 == a.max_steps
        if (step + 1) % a.log_interval == 0 or last:
            rec = {"step": step + 1, "tokens": (step + 1) * tokens_per_step,
                   "train_loss": float(np.mean(losses)),
                   "payload_bytes": sent_floats * 4,
                   "ring_bytes_est": int(sent_floats * 4 * 2 * (K - 1) / K),
                   "compute_time": compute_t, "reduce_time": reduce_t}
            if (step + 1) % a.eval_interval == 0 or last:
                rec["val_loss"] = evaluate(model, val, a.eval_iters)
                print(f"step {step+1:6d} | train {rec['train_loss']:.4f} | val {rec['val_loss']:.4f} | "
                      f"sent {rec['payload_bytes']/1e9:.3f} GB/worker | compute {compute_t:.1f}s | reduce {reduce_t:.1f}s",
                      flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()

    summary = {"final_val_loss": rec.get("val_loss"), "payload_bytes": sent_floats * 4,
               "compute_time": compute_t, "reduce_time": reduce_t, "steps": a.max_steps,
               "param_checksum": float(sum(p.detach().double().abs().sum() for p in params))}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    if a.save_model:
        torch.save({n: p.detach().cpu() for n, p in zip(names, params)}, os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
