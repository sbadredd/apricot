#!/bin/bash
# Lock-based work queue: one worker per GPU pops jobs until the queue drains (Linux).
# Usage: scripts/queue.sh <jobfile> <logdir> <timeout_seconds> [n_gpus]
# Each line of <jobfile> is a shell command; __GPU__ is replaced by cuda:<worker id>.
# Writes <logdir>/progress.log (START/DONE per job), job_<md5>.log, timeouts.log.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JOBS="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
mkdir -p "$2"; LOGDIR="$(cd "$2" && pwd)"
TMO=$3; NGPU=${4:-4}
QUEUE="$LOGDIR/queue.txt"; LOCK="$LOGDIR/queue.lock"
cp "$JOBS" "$QUEUE"; touch "$LOCK"
cd "$ROOT"

worker() {
  local gpu=$1
  while true; do
    local job
    job=$(flock "$LOCK" -c "head -n1 '$QUEUE'; sed -i '1d' '$QUEUE'")
    [ -z "$job" ] && break
    local tag
    tag=$(echo "$job" | md5sum | cut -c1-8)
    echo "[gpu$gpu] START $job" >> "$LOGDIR/progress.log"
    local t0=$SECONDS
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      timeout --signal=KILL "$TMO" bash -c "${job//__GPU__/cuda:$gpu}" \
      > "$LOGDIR/job_${tag}.log" 2>&1
    local rc=$?
    echo "[gpu$gpu] DONE rc=$rc ($((SECONDS-t0))s) $job" >> "$LOGDIR/progress.log"
    if [ $rc -eq 137 ] || [ $rc -eq 124 ]; then
      echo "TIMEOUT_KILLED $job" >> "$LOGDIR/timeouts.log"
    fi
  done
}
for g in $(seq 0 $((NGPU-1))); do worker "$g" & done
wait
echo "QUEUE DRAINED" >> "$LOGDIR/progress.log"
