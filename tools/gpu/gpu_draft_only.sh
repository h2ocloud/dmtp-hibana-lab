#!/usr/bin/env bash
# Draft-only GPU tests (the DMTP block graphs on the published checkpoint with a stand-in target; ~3-5 GiB) while the
# production service stays up. Hard limits: own systemd scope with a host-memory cap, CUDA allocator cap, own JIT caches,
# and a watchdog that stops THIS unit (only) when MemAvailable or GPU temperature crosses a limit.
#   gpu_draft_only.sh TESTARGS...      e.g.  tests/gpu/test_dmtp_graphs.py -x -q
set -u
T=${T:-$HOME/dmtp-hibana-test}; UNIT=dmtp-gputest; LOG=$T/logs/gpu-draft-only.log
START_GIB=${START_GIB:-22}; ABORT_GIB=${ABORT_GIB:-16}; ABORT_TEMP=${ABORT_TEMP:-80}
avail() { awk '/^MemAvailable:/{printf "%.1f",$2/1048576}' /proc/meminfo; }
gtemp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
ts() { TZ=Asia/Taipei date '+%F %T'; }
mkdir -p $T/logs $T/results $T/fi-base $T/triton-cache
[ "$(systemctl --user is-active $UNIT 2>/dev/null)" = active ] && { echo "$UNIT already active"; exit 1; }
a=$(avail); awk -v a="$a" -v m=$START_GIB 'BEGIN{exit !(a>=m)}' || { echo "MemAvailable $a < $START_GIB GiB: not starting"; exit 1; }
echo "$(ts) start: MemAvailable $a GiB, gpu temp $(gtemp) C, args: $*" | tee -a $LOG
SNAP=$(ls -d $T/hf/hub/models--Piggy12--Qwen4-35B-A3B-dmtp/snapshots/* | head -1)
systemd-run --user --unit=$UNIT --collect -p MemoryMax=${CAP:-12G} -p MemorySwapMax=0 -p OOMScoreAdjust=900 -p WorkingDirectory=$T/src \
  -p StandardOutput=append:$LOG -p StandardError=append:$LOG -p KillMode=control-group -p TimeoutStopSec=30 \
  -E HOME=$HOME -E PYTHONUNBUFFERED=1 -E PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin -E CUDA_HOME=/usr/local/cuda \
  -E HIBANA_RUN_GPU=1 -E DMTP_WEIGHTS=$SNAP -E HIBANA_HF_CACHE=$T/hf -E HIBANA_RESULTS=$T/results -E HF_HUB_OFFLINE=1 \
  -E FLASHINFER_WORKSPACE_BASE=$T/fi-base -E TRITON_CACHE_DIR=$T/triton-cache -E MAX_JOBS=${MAX_JOBS:-2} \
  -E PYTHONPATH=$T/tools -E DMTP_GPU_FRACTION=${FRACTION:-0.05} -E HIBANA_CONFIG_FILE=/dev/null \
  $T/src/.venv/bin/python -m pytest -p gpucap -p no:cacheprovider "$@" || { echo "systemd-run failed"; exit 1; }
min=$a
while [ "$(systemctl --user is-active $UNIT 2>/dev/null)" = active ]; do
  a=$(avail); g=$(gtemp); awk -v a="$a" -v m="$min" 'BEGIN{exit !(a<m)}' && min=$a
  if awk -v a="$a" -v m=$ABORT_GIB 'BEGIN{exit !(a<m)}' || [ "${g:-0}" -ge $ABORT_TEMP ]; then
    echo "$(ts) ABORT: MemAvailable $a GiB / gpu $g C -> stopping $UNIT" | tee -a $LOG; systemctl --user stop $UNIT; break; fi
  sleep 1; done
rc=$(systemctl --user show $UNIT -p ExecMainStatus --value 2>/dev/null)
echo "$(ts) end: min MemAvailable $min GiB, gpu temp $(gtemp) C, unit state $(systemctl --user is-active $UNIT 2>/dev/null)" | tee -a $LOG
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tee -a $LOG
