#!/usr/bin/env bash
# Unattended overnight training of the C1 (acceleration) policy. Meant to be started by a systemd user timer:
#
#   systemd-run --user --on-calendar='2026-12-21 21:30:00' --unit=go1-c1-night \
#       --setenv=DEADLINE=2026-12-22T08:00+05:30 "$PWD/tools/night_run.sh"
#
# 1. Stops the anytraverse-sim containers (agreed for this run; restart them with their own compose files).
# 2. Waits up to WAIT_MIN minutes until the GPU has room for ENVS robots.
# 3. Starts docker/run.sh train with the deadline. With less room, it takes as many robots as fit.
# 4. If the run dies within its first 15 minutes (for example out of memory), retries with 8192 robots fewer.
# Everything is logged to logs/night_run_<date>.log.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec >>"logs/night_run_$(date +%Y%m%d_%H%M).log" 2>&1

DEADLINE=${DEADLINE:-}           # e.g. 2026-12-22T08:00+05:30; empty = run until stopped
ACTION=${ACTION:-acceleration}
EXPERIMENT=${EXPERIMENT:-c1_full}
ENVS=${ENVS:-40960}
BASE_MIB=${BASE_MIB:-1100}      # GPU memory of a run apart from the robots (40960 robots: 15.7 GB measured)
PER_ENV_MIB=${PER_ENV_MIB:-0.37} # per robot, from the sizing in docs/c1_actions.md
MARGIN_MIB=${MARGIN_MIB:-1000}  # videos and spare
WAIT_MIN=${WAIT_MIN:-30}
MIN_ENVS=${MIN_ENVS:-8192}          # fewer robots than this: give up
CHECK_S=${CHECK_S:-900}            # a run that dies within this time is retried with fewer robots
NAME=${GO1_CONTAINER:-go1-offroad-train}
say() { echo "$(date '+%F %T') $*"; }

say "run $ACTION/$EXPERIMENT, deadline ${DEADLINE:-none}, wanted $ENVS robots"
for c in $(docker ps --format '{{.Names}}' | grep '^anytraverse-sim-'); do
  docker stop -t 30 "$c" >/dev/null && say "stopped $c"
done

fits() { awk -v f="$1" -v b="$BASE_MIB" -v p="$PER_ENV_MIB" -v m="$MARGIN_MIB" \
  'BEGIN { n = int((f - b - m) / p / 4096) * 4096; print (n < 0 ? 0 : n) }'; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

for ((i = 0; i <= WAIT_MIN * 2; i++)); do
  n=$(fits "$(free_mib)")
  [ "$n" -ge "$ENVS" ] && break
  [ $i -eq 0 ] && { say "GPU busy:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; }
  sleep 30
done
n=$(( n < ENVS ? n : ENVS ))
say "free $(free_mib) MiB -> $n robots"

for attempt in 1 2 3; do
  if [ "$n" -lt "$MIN_ENVS" ]; then say "not enough GPU memory, giving up"; exit 1; fi
  docker/run.sh train action=$ACTION experiment=$EXPERIMENT ${DEADLINE:+deadline=$DEADLINE} env.scene.num_envs=$n
  started=$(date +%s)
  while [ $(( $(date +%s) - started )) -lt $CHECK_S ] && docker ps --format '{{.Names}}' | grep -qx "$NAME"; do sleep 20; done
  if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then say "running with $n robots"; exit 0; fi
  say "attempt $attempt with $n robots ended early, exit $(docker inspect -f '{{.State.ExitCode}}' "$NAME" 2>/dev/null):"
  docker logs --tail 15 "$NAME" 2>&1
  n=$(( n - 8192 ))
done
say "gave up"
exit 1
