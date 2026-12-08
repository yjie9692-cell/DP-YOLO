#!/bin/bash
# Lane B (restarted 2026-12-03 22:5x).
# The original run_matrix queue lost runs because write_summary() crashed on a
# None AP (M_test has no Healthy) and killed the parent process mid-queue, and
# a later `--summary` invocation wrongly launched the whole matrix. Both bugs
# are fixed, but this lane is driven by an explicit run list so that a single
# failed run can never take the rest of the queue down with it.
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
LOG=/root/peanut_supp/log_laneB2.txt

for arm in F_base_custom_s0 F_base_custom_s1 F_base_custom_s2 \
           F_p2_custom_s1 F_p2_custom_s2 \
           F_base_ciou_s2 F_p2_ciou_s2 M_base_ciou; do
    echo "[$(date '+%F %T')] >>> $arm" >> "$LOG"
    "$PY" run_one.py "results/specs/$arm.json" >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] <<< $arm rc=$rc" >> "$LOG"
    if [ $rc -ne 0 ]; then
        echo "[$(date '+%F %T')] !!! $arm failed, continuing with the next run" >> "$LOG"
    fi
done
echo "[$(date '+%F %T')] lane B complete" >> "$LOG"
