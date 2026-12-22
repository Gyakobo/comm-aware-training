"""Distributed training with three communication strategies, instrumented for time and bytes.

  ddp          : all-reduce the full gradient after backward (no overlap; clean comm timing)
  ddp_overlap  : PyTorch DistributedDataParallel, bucketed all-reduce overlapped with backward
                 (the real-world baseline)
  powersgd     : DDP with PyTorch's PowerSGD hook (low-rank gradient compression, error feedback)
  topk         : send only the top-k gradient entries each step, with error feedback
  diloco       : AdamW locally for H steps, then all-reduce the parameter change (outer Nesterov SGD)

For ddp_overlap and powersgd, communication runs inside backward, so it cannot be timed
separately: comm_time is null and compute_time is the whole step. Use time-to-target and
NIC byte counters for those.

Launch with torchrun (one process per worker). Every method uses the same model, data,
inner optimizer and token budget, so differences come from communication alone.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from model import GPT, GPTConfig, PRESETS


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["ddp", "ddp_overlap", "powersgd", "topk", "diloco"], default="ddp")
    p.add_argument("--model", choices=list(PRESETS), default="s10")
    p.add_argument("--data", default="data/tinystories", help="dir with train.bin/val.bin, or 'synthetic'")
    p.add_argument("--batch_size", type=int, default=16, help="per worker")
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--topk_ratio", type=float, default=0.01)
    p.add_argument("--powersgd_rank", type=int, default=4)
    p.add_argument("--powersgd_no_warm_start", action="store_true")
    p.add_argument("--powersgd_no_error_feedback", action="store_true")
    p.add_argument("--save_model", action="store_true", help="rank 0 saves final weights to model.pt")
    p.add_argument("--powersgd_start", type=int, default=None,
                   help="step to switch from plain all-reduce to PowerSGD (default: --warmup)")
    p.add_argument("--H", type=int, default=50, help="DiLoCo inner steps per sync")
    p.add_argument("--outer_lr", type=float, default=0.7)
    p.add_argument("--outer_momentum", type=float, default=0.9)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--target_loss", type=float, default=None, help="stop once val loss <= this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/debug")
    p.add_argument("--condition", default="local", help="network-condition label, matches netconds/<label>.json")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--iface", default=None, help="NIC to read real tx/rx byte counters from, e.g. eth0")
    return p.parse_args()


# ---------------------------------------------------------------- data
class Batches:
    def __init__(self, path, split, block, batch, seed, device):
        if path == "synthetic":
            # Repeating random motif: learnable, so loss falls. For pipeline tests only.
            motif = np.random.default_rng(1234).integers(0, 2000, size=4096)
            self.data = np.tile(motif, 64).astype(np.int64)
        else:
            self.data = np.memmap(os.path.join(path, f"{split}.bin"), dtype=np.uint16, mode="r")
        self.block, self.batch, self.device = block, batch, device
        self.rng = np.random.default_rng(seed)

    def get(self):
        ix = self.rng.integers(0, len(self.data) - self.block - 1, size=self.batch)
        x = np.stack([self.data[i:i + self.block] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + self.block] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)


# ---------------------------------------------------------------- communication
class Comm:
    """Wraps collectives; accumulates wall time and estimated bytes sent by this worker."""

    def __init__(self, world, device):
        self.world, self.device = world, device
        self.time = 0.0
        self.bytes_est = 0  # ring-algorithm estimate of bytes this worker sends
        self.calls = 0

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def allreduce_mean(self, t):
        self._sync(); t0 = time.perf_counter()
        dist.all_reduce(t)
        t.div_(self.world)
        self._sync(); self.time += time.perf_counter() - t0
        self.bytes_est += int(2 * (self.world - 1) / self.world * t.numel() * t.element_size())
        self.calls += 1

    def allgather(self, t):
        self._sync(); t0 = time.perf_counter()
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t)
        self._sync(); self.time += time.perf_counter() - t0
        self.bytes_est += (self.world - 1) * t.numel() * t.element_size()
        self.calls += 1
        return out


def nic_bytes(iface):
    if not iface:
        return None
    base = f"/sys/class/net/{iface}/statistics"
    try:
        with open(f"{base}/tx_bytes") as f:
            tx = int(f.read())
        with open(f"{base}/rx_bytes") as f:
            rx = int(f.read())
        return tx, rx
    except OSError:
        return None


def flat_grads(params):
    return torch.cat([p.grad.reshape(-1) for p in params])


def unflatten_into_grads(flat, params):
    i = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[i:i + n].view_as(p))
        i += n


# ---------------------------------------------------------------- methods
class TopK:
    def __init__(self, n, ratio, device):
        self.k = max(1, int(ratio * n))
        self.err = torch.zeros(n, device=device)

    def reduce(self, flat, comm):
        acc = flat + self.err
        idx = torch.topk(acc.abs(), self.k, sorted=False).indices
        vals = acc[idx]
        self.err = acc
        self.err[idx] = 0.0
        all_vals = comm.allgather(vals.float())
        all_idx = comm.allgather(idx.to(torch.int32))
        dense = torch.zeros_like(flat)
        for v, i in zip(all_vals, all_idx):
            dense.index_add_(0, i.long(), v)
        return dense / comm.world


class DiLoCo:
    def __init__(self, params, outer_lr, momentum):
        self.globals = [torch.nn.Parameter(p.detach().clone()) for p in params]
        self.opt = torch.optim.SGD(self.globals, lr=outer_lr, momentum=momentum, nesterov=True)

    @torch.no_grad()
    def sync(self, params, comm):
        delta = torch.cat([(g - p).reshape(-1) for g, p in zip(self.globals, params)])
        comm.allreduce_mean(delta)  # outer "pseudo-gradient"
        i = 0
        for g in self.globals:
            n = g.numel()
            g.grad = delta[i:i + n].view_as(g).clone()
            i += n
        self.opt.step()
        for g, p in zip(self.globals, params):
            p.copy_(g)


def powersgd_bytes_per_step(params, rank, world):
    """Ring-estimate of bytes sent per step once PowerSGD is on. Mirrors the hook's rule:
    a gradient is compressed (sent as P and Q) only if that is at least 2x smaller; others go uncompressed."""
    floats = 0
    for p in params:
        if p.dim() >= 2:
            n, m = p.shape[0], p.numel() // p.shape[0]
            r = min(rank, n, m)
            floats += (n + m) * r if n * m >= 2 * (n + m) * r else n * m
        else:
            floats += p.numel()
    return int(2 * (world - 1) / world * floats * 4)


# ---------------------------------------------------------------- main
def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    prog = (step - a.warmup) / max(1, a.max_steps - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


@torch.no_grad()
def evaluate(model, val, iters):
    model.eval()
    losses = [model(*val.get())[1].item() for _ in range(iters)]
    model.train()
    return float(np.mean(losses))


def main():
    a = get_args()
    if a.method == "diloco" and (a.eval_interval % a.H or a.max_steps % a.H):
        raise SystemExit("for diloco, --eval_interval and --max_steps must be multiples of --H "
                         "(evaluate and finish only at sync points)")
    overlap = a.method in ("ddp_overlap", "powersgd")

    use_cuda = a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)

    torch.manual_seed(a.seed)  # same init on every worker
    cfg = GPTConfig(block_size=a.block_size, **PRESETS[a.model])
    model = GPT(cfg).to(device)
    params = list(model.parameters())
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(model.optim_groups(a.weight_decay), lr=a.lr, betas=(0.9, 0.95), fused=use_cuda)
    for p in params:
        p.grad = torch.zeros_like(p)

    fwd = model
    full_ar_bytes = int(2 * (world - 1) / world * n_params * 4)
    psgd_bytes = None
    if overlap:
        from torch.nn.parallel import DistributedDataParallel as DDP
        # gloo can interleave PowerSGD's per-bucket collectives differently across ranks; one bucket
        # avoids that on CPU. GPU runs (NCCL) keep the default buckets and full overlap.
        one_bucket = a.method == "powersgd" and not use_cuda
        fwd = DDP(model, device_ids=[local_rank] if use_cuda else None,
                  bucket_cap_mb=10_000 if one_bucket else 25)
        if a.method == "powersgd":
            from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as psgd
            start = a.powersgd_start if a.powersgd_start is not None else max(2, a.warmup)
            a.powersgd_start = start
            state = psgd.PowerSGDState(process_group=None, matrix_approximation_rank=a.powersgd_rank,
                                       start_powerSGD_iter=start,
                                       warm_start=not a.powersgd_no_warm_start,
                                       use_error_feedback=not a.powersgd_no_error_feedback)
            names_by_id = {id(p): n for n, p in model.named_parameters()}
            buckets_seen = {}

            def recording_hook(st, bucket):
                # Record which parameters share each bucket at the first compressed step (DDP rebuilds
                # its buckets after step 1); sim.py uses it to reproduce PowerSGD's Q seeding exactly.
                if rank == 0 and st.iter == st.start_powerSGD_iter and bucket.index() not in buckets_seen:
                    buckets_seen[bucket.index()] = [names_by_id[id(p)] for p in bucket.parameters()]
                    if bucket.is_last():
                        with open(os.path.join(a.out, "bucket_order.json"), "w") as f:
                            json.dump([buckets_seen[i] for i in sorted(buckets_seen)], f)
                return psgd.powerSGD_hook(st, bucket)

            fwd.register_comm_hook(state, recording_hook)
            psgd_bytes = powersgd_bytes_per_step(params, a.powersgd_rank, world)

    train = Batches(a.data, "train", a.block_size, a.batch_size, a.seed * 1000 + rank, device)
    val = Batches(a.data, "val", a.block_size, a.batch_size, 999_999, device)  # identical on all ranks
    comm = Comm(world, device)
    topk = TopK(n_params, a.topk_ratio, device) if a.method == "topk" else None
    diloco = DiLoCo(params, a.outer_lr, a.outer_momentum) if a.method == "diloco" else None

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "metrics.jsonl"), "w") if rank == 0 else None
    if rank == 0:
        with open(os.path.join(a.out, "config.json"), "w") as f:
            json.dump({**vars(a), "world": world, "n_params": n_params, "device": str(device)}, f, indent=2)
        print(f"{a.method} | {a.model} ({n_params/1e6:.1f}M params) | world={world} | {device}", flush=True)

    nic0 = nic_bytes(a.iface)
    dist.barrier()
    t_start = time.perf_counter()
    eval_time = compute_time = compress_time = 0.0
    reached = None
    step = 0
    for step in range(a.max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)

        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        x, y = train.get()
        _, loss = fwd(x, y)
        opt.zero_grad(set_to_none=False)
        loss.backward()
        if use_cuda:
            torch.cuda.synchronize()
        compute_time += time.perf_counter() - t0

        if overlap:  # gradients were averaged inside backward
            comm.bytes_est += psgd_bytes if (psgd_bytes and step >= a.powersgd_start) else full_ar_bytes
            comm.calls += 1
        elif a.method == "ddp":
            flat = flat_grads(params)
            comm.allreduce_mean(flat)
            unflatten_into_grads(flat, params)
        elif a.method == "topk":
            torch.nn.utils.clip_grad_norm_(params, a.grad_clip)  # clip local grad before compressing
            t0, c0 = time.perf_counter(), comm.time
            unflatten_into_grads(topk.reduce(flat_grads(params), comm), params)
            compress_time += (time.perf_counter() - t0) - (comm.time - c0)  # select/scatter cost only

        t0 = time.perf_counter()
        if a.method != "topk":
            torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
        opt.step()
        if use_cuda:
            torch.cuda.synchronize()
        compute_time += time.perf_counter() - t0

        if diloco and (step + 1) % a.H == 0:
            diloco.sync(params, comm)

        train_time = time.perf_counter() - t_start - eval_time
        rec = None
        if rank == 0 and (step + 1) % a.log_interval == 0:
            rec = {"step": step + 1, "train_time": train_time, "compute_time": compute_time,
                   "compress_time": compress_time, "comm_time": None if overlap else comm.time, "bytes_sent_est": comm.bytes_est, "train_loss": loss.item()}

        if (step + 1) % a.eval_interval == 0 or step + 1 == a.max_steps:
            t0 = time.perf_counter()
            vl = evaluate(model, val, a.eval_iters)
            stop = torch.tensor([1 if (a.target_loss is not None and vl <= a.target_loss) else 0],
                                device=device)
            dist.broadcast(stop, 0)  # keep all ranks in lockstep; excluded from comm stats
            eval_time += time.perf_counter() - t0
            if rank == 0:
                rec = rec or {"step": step + 1, "train_time": train_time, "compute_time": compute_time,
                              "compress_time": compress_time, "comm_time": None if overlap else comm.time, "bytes_sent_est": comm.bytes_est,
                              "train_loss": loss.item()}
                rec["val_loss"] = vl
                print(f"step {step+1:5d} | val {vl:.4f} | train_time {train_time:7.1f}s "
                      + ("| comm  (overlapped) " if overlap else f"| comm {comm.time:6.1f}s ") + f"| sent {comm.bytes_est/1e9:.3f} GB", flush=True)
            if stop.item():
                reached = {"step": step + 1, "train_time": train_time, "val_loss": vl}
                if rec:
                    log.write(json.dumps(rec) + "\n")
                break
        if rec:
            log.write(json.dumps(rec) + "\n")

    nic1 = nic_bytes(a.iface)
    summary = {
        "rank": rank, "method": a.method, "steps": step + 1,
        "train_time": time.perf_counter() - t_start - eval_time,
        "compute_time": compute_time, "compress_time": compress_time,
        "comm_time": None if overlap else comm.time, "comm_calls": comm.calls,
        "bytes_sent_est": comm.bytes_est,
        "nic_tx_bytes": (nic1[0] - nic0[0]) if nic0 and nic1 else None,
        "nic_rx_bytes": (nic1[1] - nic0[1]) if nic0 and nic1 else None,
        "tokens": (step + 1) * a.batch_size * a.block_size * world,
        "target_reached": reached,
        # identical across ranks when workers are in sync (ddp/topk always; diloco right after a sync)
        "param_checksum": float(sum(p.detach().double().sum().item() for p in params)),
    }
    with open(os.path.join(a.out, f"summary_rank{rank}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if a.save_model and rank == 0:
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters()}, os.path.join(a.out, "model.pt"))
    if log:
        log.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
