"""Drive the 4-node cluster from your laptop over ssh.

hosts.txt, one node per line, node 0 (the master) first:
    <ssh target>  <private ip>  <network interface>
    ubuntu@3.91.10.2  10.0.1.11  ens5

Commands
    python cluster.py netem --rate 100mbit --delay 25ms   # shape egress on every node
    python cluster.py netem --clear
    python cluster.py measure --label cross-region         # iperf3 + ping, node 0 <-> each node
    python cluster.py run -- --method ddp --model s10 ...   # one training run on all nodes
    python cluster.py sweep --condition cross-region        # every method x size x seed, resumable
    python cluster.py fetch                                 # copy runs/ and netconds/ back here
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading


def read_hosts(path):
    hosts = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            ssh, ip, iface = line.split()
            hosts.append(dict(ssh=ssh, ip=ip, iface=iface))
    return hosts


def ssh(host, cmd, capture=False):
    full = ["ssh", "-o", "StrictHostKeyChecking=accept-new", host["ssh"], cmd]
    if capture:
        return subprocess.run(full, capture_output=True, text=True)
    return subprocess.run(full)


def on_all(hosts, make_cmd, stream_rank0=True):
    """Run make_cmd(i, host) on every node in parallel; print node 0's output live."""
    rcs = [None] * len(hosts)

    def go(i, h):
        p = subprocess.Popen(["ssh", "-o", "StrictHostKeyChecking=accept-new", h["ssh"], make_cmd(i, h)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = []
        for line in p.stdout:
            if i == 0 and stream_rank0:
                print(line, end="", flush=True)
            tail = (tail + [line])[-30:]
        rcs[i] = p.wait()
        if rcs[i] != 0 and i != 0:
            print(f"--- node {i} failed (rc={rcs[i]}), last lines:\n" + "".join(tail), flush=True)

    ts = [threading.Thread(target=go, args=(i, h)) for i, h in enumerate(hosts)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return rcs


def cmd_netem(a, hosts):
    for h in hosts:
        if a.clear:
            c = f"sudo tc qdisc del dev {h['iface']} root 2>/dev/null; tc qdisc show dev {h['iface']}"
        else:
            c = f"sudo tc qdisc replace dev {h['iface']} root netem rate {a.rate} delay {a.delay} && tc qdisc show dev {h['iface']}"
        r = ssh(h, c, capture=True)
        print(f"{h['ssh']}: {r.stdout.strip()} {r.stderr.strip()}")


def cmd_measure(a, hosts):
    for h in hosts[1:]:
        ssh(h, "pkill iperf3; nohup iperf3 -s -D >/dev/null 2>&1", capture=True)
    res = dict(label=a.label, pairs=[])
    for i, h in enumerate(hosts[1:], start=1):
        bw = ssh(hosts[0], f"iperf3 -c {h['ip']} -t {a.seconds} -J", capture=True)
        pg = ssh(hosts[0], f"ping -c {a.pings} -q {h['ip']}", capture=True)
        mbps = json.loads(bw.stdout)["end"]["sum_received"]["bits_per_second"] / 1e6
        rtt = pg.stdout.strip().splitlines()[-1].split("=")[1].split("/")  # min/avg/max/mdev
        pair = dict(dst_node=i, mbps=mbps, rtt_ms_min=float(rtt[0]), rtt_ms_avg=float(rtt[1]),
                    rtt_ms_max=float(rtt[2]), rtt_ms_mdev=float(rtt[3].split()[0]))
        res["pairs"].append(pair)
        print(f"node0 -> node{i}: {mbps:8.1f} Mbit/s, RTT avg {pair['rtt_ms_avg']:.2f} ms")
    for h in hosts[1:]:
        ssh(h, "pkill iperf3", capture=True)
    out = os.path.join(a.repo, "netconds", f"{a.label}.json")
    ssh(hosts[0], f"mkdir -p {a.repo}/netconds && cat > {out} <<'EOF'\n{json.dumps(res, indent=2)}\nEOF")
    print(f"saved on node 0: {out}")


def train_cmd(a, hosts, train_args):
    def make(i, h):
        env = f"NCCL_SOCKET_IFNAME={h['iface']} NCCL_IB_DISABLE=1 OMP_NUM_THREADS=4"
        tr = (f"torchrun --nnodes {len(hosts)} --nproc_per_node 1 --node_rank {i} "
              f"--master_addr {hosts[0]['ip']} --master_port {a.port} train.py "
              f"{' '.join(shlex.quote(x) for x in train_args)} --iface {h['iface']}")
        return f"cd {a.repo} && {a.activate} {env} {tr}"
    return make


def cmd_run(a, hosts, train_args):
    rcs = on_all(hosts, train_cmd(a, hosts, train_args))
    if any(rcs):
        sys.exit(f"run failed: return codes {rcs}")


def cmd_sweep(a, hosts):
    for size in a.sizes:
        for method in a.methods:
            for seed in a.seeds:
                name = f"{a.condition}_{method}_{size}_s{seed}"
                done = ssh(hosts[0], f"test -f {a.repo}/runs/{name}/summary_rank0.json", capture=True).returncode == 0
                if done:
                    print(f"skip {name} (done)")
                    continue
                print(f"=== {name}", flush=True)
                args = ["--method", method, "--model", size, "--seed", str(seed),
                        "--condition", a.condition, "--out", f"runs/{name}"] + a.extra
                rcs = on_all(hosts, train_cmd(a, hosts, args))
                if any(rcs):
                    print(f"!!! {name} failed {rcs}; continuing", flush=True)


def cmd_fetch(a, hosts):
    for d in ("runs", "netconds"):
        subprocess.run(["rsync", "-az", f"{hosts[0]['ssh']}:{a.repo}/{d}/", f"{d}/"])


def main():
    argv = sys.argv[1:]
    train_args = []
    if "--" in argv:
        k = argv.index("--")
        argv, train_args = argv[:k], argv[k + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--hosts", default="hosts.txt")
    p.add_argument("--repo", default="~/comm-aware-training", help="repo path on the nodes")
    p.add_argument("--activate", default="source .venv/bin/activate &&", help="prefix to enter the env on nodes")
    p.add_argument("--port", default="29500")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("netem"); s.add_argument("--rate", default="1gbit"); s.add_argument("--delay", default="0ms"); s.add_argument("--clear", action="store_true")
    s = sub.add_parser("measure"); s.add_argument("--label", required=True); s.add_argument("--seconds", type=int, default=10); s.add_argument("--pings", type=int, default=20)
    sub.add_parser("run")
    s = sub.add_parser("sweep"); s.add_argument("--condition", required=True)
    s.add_argument("--sizes", nargs="+", default=["s10", "s50"])
    s.add_argument("--methods", nargs="+", default=["ddp", "ddp_overlap", "powersgd", "diloco"])
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    s.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra train.py args, must come last")
    sub.add_parser("fetch")
    a = p.parse_args(argv)
    hosts = read_hosts(a.hosts)
    {"netem": lambda: cmd_netem(a, hosts), "measure": lambda: cmd_measure(a, hosts),
     "run": lambda: cmd_run(a, hosts, train_args), "sweep": lambda: cmd_sweep(a, hosts),
     "fetch": lambda: cmd_fetch(a, hosts)}[a.cmd]()


if __name__ == "__main__":
    main()
