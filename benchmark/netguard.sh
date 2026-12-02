#!/bin/bash
# Pause a campaign driver while the cluster's bridge is unreachable.
#
#   setsid nohup bash benchmark/netguard.sh DRIVER_PID BRIDGE_HOST > guard.log 2>&1 &
#
# DRIVER_PID must be the python process itself, e.g.
#   pgrep -f '^python3 -u validation/campaign.py'
# A driver started with `setsid` from a shell is often a child of a setsid that
# forked and exited at once: its pid (or $!) is gone within seconds, and the
# guard would stop with it. A loose `pgrep -f campaign.py` also matches any
# shell whose command line merely mentions the script.
#
# Every SSH call the driver makes shares one master connection to BRIDGE_HOST
# (ControlMaster in ~/.ssh/config). When that connection dies, each call would
# open a new one, and six workers retrying turn a network outage into a steady
# burst of connection attempts from the client's network, which some
# institutional firewalls answer by blocking the machine. So:
#   - every 30 s, ask the local master whether it is alive (no network traffic);
#   - after two misses in a row, SIGSTOP the driver;
#   - while it is stopped, make one connection attempt every 5 minutes and
#     SIGCONT the driver once one succeeds.
# Runs already on the cluster are unaffected; rows the driver recorded as
# unreachable are not terminal, so a later `campaign.py --resume` reruns them.
# The script exits when the driver does.
PID=${1:?driver pid}
HOST=${2:?bridge host alias from ~/.ssh/config}
misses=0
paused=0
stamp() { date -u +%FT%TZ; }
echo "[INFO] $(stamp) guarding driver $PID"
while kill -0 "$PID" 2>/dev/null; do
  if [ "$paused" = 0 ]; then
    if ssh -O check "$HOST" >/dev/null 2>&1; then misses=0; else misses=$((misses + 1)); fi
    if [ "$misses" -ge 2 ]; then
      kill -STOP "$PID"; paused=1
      echo "[WARN] $(stamp) bridge connection lost; driver paused"
    fi
    sleep 30
  else
    sleep 300
    if timeout 40 ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" true >/dev/null 2>&1; then
      kill -CONT "$PID"; paused=0; misses=0
      echo "[OK] $(stamp) bridge reachable again; driver resumed"
    else
      echo "[INFO] $(stamp) bridge still unreachable; next attempt in 5 minutes"
    fi
  fi
done
echo "[INFO] $(stamp) driver $PID has exited; guard stops"
