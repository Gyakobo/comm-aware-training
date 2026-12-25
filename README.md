# comm-aware-training

## Paper: PowerSGD with AdamW at small scale

*PowerSGD with AdamW at Small Scale: Rank, Warm Start, and Error Feedback in Communication-Compressed Language Model Training* (A. Gyakobo, submitted to ICAIBDAQS 2027). Manuscript: `paper/icaibdaqs/`. Run logs, summaries and figures: `results/icaibdaqs/`.

Everything runs on one GPU: `sim.py` simulates 4 data-parallel workers exactly, and `tests/test_sim_equiv.sh` checks it against real 4-process PyTorch DDP with the PowerSGD hook (final weights agree to within 1e-5).

```bash
pip install -r requirements.txt
python data/prepare.py                                   # TinyStories, GPT-2 tokenizer
bash tests/test_sim_equiv.sh                             # simulator vs real DDP (CPU, a few minutes)
STEPS=6000 bash scripts/run_icaibdaqs.sh lr              # learning-rate sweep (DDP)
STEPS=6000 LR=4e-3 bash scripts/run_icaibdaqs.sh main    # 7 setups x 3 seeds
python3 analysis/paper_icaibdaqs.py runs/icaibdaqs paper/icaibdaqs/figures   # every number and figure in the paper
```

On an RTX 3070 Ti each 6,000-step run takes about 22 minutes.

## Communication-aware training under network constraints (work in progress)

When does cutting communication (gradient compression, infrequent sync) actually reach a target loss faster than synchronous data-parallel training on real cloud networks? And does a simple compute + communication cost model predict the crossover?

Methods (`--method`), all with the same model, data, AdamW inner optimizer and token budget:

| method   | what crosses the network                                   |
|----------|------------------------------------------------------------|
| `ddp`         | full gradient all-reduce after backward, every step (no overlap; clean comm timing for the cost model) |
| `ddp_overlap` | PyTorch DDP: bucketed all-reduce overlapped with backward (the real-world baseline) |
| `powersgd`    | PyTorch DDP + PowerSGD hook: rank-`r` gradient compression with error feedback, on after warmup |
| `topk`        | top-k gradient entries + indices, every step, error feedback (ablation; not in the default sweep) |
| `diloco`      | parameter change all-reduce every `H` steps, outer Nesterov SGD |

`ddp_overlap` and `powersgd` communicate inside backward, so their `comm_time` is null; compare them on time-to-target and NIC bytes. `ddp` and `diloco` keep compute and network time separate, which is what the cost model is checked against.

Models: `s10` (~9.9M params) and `s50` (~51M), nanoGPT-style, GPT-2 tokenizer, TinyStories.

## Setup (Mac)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/prepare.py --max_docs 50000     # dev subset; drop the flag for the full set
```

## 1. Quick check, no shaping (native, 4 processes)

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=4 train.py \
  --method diloco --data synthetic --max_steps 60 --batch_size 4 --block_size 64 \
  --eval_interval 20 --H 10 --out runs/smoke_diloco
```

## 2. Shaped network (Docker, 4 containers, `tc netem`)

Needs Docker Desktop. Each container is one worker with its own shaped NIC.

```bash
docker compose build
NET_DELAY_MS=25 NET_RATE_MBIT=100 \
TRAIN_ARGS="--method ddp --data data/tinystories --max_steps 300 --out runs/ddp_100mbit_50rtt" \
  docker compose up --abort-on-container-exit
docker compose down
```

- `NET_DELAY_MS` is applied on each sender, so round-trip time is 2x the value.
- `NET_RATE_MBIT` caps each worker's egress.
- `CPUS_PER_WORKER` (default 1) sets each container's CPU limit. Keep the total within Docker Desktop's allocation, or compute contention will distort timings.
- `--iface eth0` is passed automatically, so summaries include real NIC tx/rx byte counts next to the estimate.

## Outputs

Each run writes `runs/<name>/`:
- `config.json`
- `metrics.jsonl`: step, train_time, compute_time, compress_time, comm_time, bytes_sent_est, train/val loss
- `summary_rank{r}.json`: per-worker totals, NIC bytes, `target_reached`, `param_checksum` (should match across ranks)

Times exclude evaluation. `compress_time` is top-k selection and scatter cost, separate from network time.

```bash
python analysis/summarize.py runs/*
```

Use `--target_loss X` to stop each run as soon as val loss reaches X (time-to-target).

## Tests

```bash
bash tests/test_cpu.sh    # every method, 4 workers; checks loss drops and ranks stay in sync
```

## Cloud (driven from the Mac over ssh)

List the 4 VMs in `hosts.txt` (format in `hosts.example.txt`, master first). Each node needs the repo, a venv and `data/tinystories/`. `train.py` switches to NCCL automatically when CUDA is present.

```bash
python cluster.py measure --label cross-region         # iperf3 + ping -> netconds/cross-region.json
python cluster.py netem --rate 100mbit --delay 25ms    # optional extra shaping on every node
python cluster.py sweep --condition cross-region -- --data data/tinystories --max_steps 3000
python cluster.py fetch                                # pull runs/ and netconds/ back
python analysis/summarize.py runs/*
python analysis/cost_model.py runs/*                   # predicted vs measured step time
```

`sweep` runs every method x model x seed (default methods: ddp, ddp_overlap, powersgd, diloco) and skips runs that already finished, so it can be restarted.
