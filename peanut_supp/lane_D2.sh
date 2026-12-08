#!/bin/bash
# Lane D2 -- M_base_ciou promoted to first position (three-level is now the main model,
# so the cleanest M-only vs Mixed contrast is Three-level: M_base_ciou vs F_base_ciou).
# Gate unchanged: lane_A.sh must have exited and free VRAM must hold >= 9000 MiB twice.
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
LOG=/root/peanut_supp/log_laneD2.txt

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "lane D2 waiting for lane A to finish"
prev=0
for i in $(seq 1 720); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    a_alive=0; pgrep -f 'lane_A\.sh' > /dev/null && a_alive=1
    if [ "${free:-0}" -ge 9000 ] && [ "$prev" -ge 9000 ] && [ "$a_alive" = 0 ]; then
        log "gate open: free=${free} prev=${prev} a_alive=$a_alive"
        break
    fi
    [ $((i % 12)) -eq 0 ] && log "still waiting: free=${free} a_alive=$a_alive"
    prev=$free
    sleep 300
done

for arm in M_base_ciou; do  # F_p2_custom_s2 cancelled 2026-12-07
    log ">>> $arm"
    "$PY" run_one.py "results/specs/$arm.json" >> "$LOG" 2>&1
    rc=$?
    log "<<< $arm rc=$rc"
    [ $rc -ne 0 ] && log "!!! $arm failed"
done
log "lane D2 complete"
