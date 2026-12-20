#!/usr/bin/env bash
# Apply netem shaping to one interface's egress.
#   shape.sh IFACE DELAY_MS RATE_MBIT     (0 = leave that dimension unshaped)
# Delay is one-way per sender, so with every worker shaped the round trip is 2 x DELAY_MS.
# On a cloud VM, run with sudo.
set -euo pipefail
IFACE=${1:?iface}; DELAY=${2:-0}; RATE=${3:-0}

tc qdisc del dev "$IFACE" root 2>/dev/null || true
if [[ "$DELAY" == 0 && "$RATE" == 0 ]]; then
  echo "[shape] $IFACE: unshaped"; exit 0
fi
args=()
[[ "$DELAY" != 0 ]] && args+=(delay "${DELAY}ms")
[[ "$RATE" != 0 ]] && args+=(rate "${RATE}mbit")
tc qdisc add dev "$IFACE" root netem "${args[@]}" limit 100000
echo "[shape] $IFACE: $(tc qdisc show dev "$IFACE")"
