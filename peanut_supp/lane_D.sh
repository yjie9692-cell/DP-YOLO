#!/bin/bash
# Lane D -- 等 A 道（M_p2_ciou）收尾后再起，避免三路 P2 同时压显存。
# 开闸条件：lane_A.sh 已退出 且 连续两次空闲显存 >= 9000 MiB。
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
LOG=/root/peanut_supp/log_laneD.txt

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "lane D waiting for lane A to finish"
prev=0
for i in $(seq 1 720); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    a_alive=0; pgrep -f 'lane_A\.sh' > /dev/null && a_alive=1
    if [ "${free:-0}" -ge 9000 ] && [ "$prev" -ge 9000 ] && [ "$a_alive" = 0 ]; then
        log "gate open: free=${free} prev=${prev} a_alive=$a_alive"
        break
    fi
    [ $((i % 12)) -eq 0 ] && log "still waiting: free=${free} prev=${prev} a_alive=$a_alive"
    prev=$free
    sleep 300
done

for arm in F_p2_custom_s2 M_base_ciou; do
    log ">>> $arm"
    "$PY" run_one.py "results/specs/$arm.json" >> "$LOG" 2>&1
    rc=$?
    log "<<< $arm rc=$rc"
    [ $rc -ne 0 ] && log "!!! $arm failed"
done
log "lane D complete"
