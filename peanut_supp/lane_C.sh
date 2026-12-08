#!/bin/bash
# Lane C -- 立即起跑的补跑队列（GPU 现在只有 M_p2_ciou 一路，空闲 14.8 GB）。
# 只放一个 run，避免和 D 道同时抢出两路 P2。
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
LOG=/root/peanut_supp/log_laneC.txt

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "lane C start"
for arm in F_p2_custom_s1; do  # s2 cancelled 2026-12-07
    log ">>> $arm"
    "$PY" run_one.py "results/specs/$arm.json" >> "$LOG" 2>&1
    rc=$?
    log "<<< $arm rc=$rc"
    [ $rc -ne 0 ] && log "!!! $arm failed"
done
log "lane C complete"
