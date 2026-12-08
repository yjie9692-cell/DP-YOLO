#!/bin/bash
# Lane B -- 13.20M control arms + remaining P2 cells + M-only control
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
L=/root/peanut_supp/log_laneB.txt
run() { echo "[$(date '+%F %T')] >>> $*" >> $L; $PY -u run_matrix.py --device 0 --epochs 300 "$@" >> $L 2>&1; }
: > $L
run --groups factorial --only F_base_ciou --seeds 0,1,2
run --groups factorial --only F_base_custom --seeds 0,1,2
run --groups factorial --only F_p2_custom_s1 --seeds 1
run --groups factorial --only F_p2_custom_s2 --seeds 2
run --groups monly --only M_base_ciou --seeds 0
echo "[$(date '+%F %T')] LANE B DONE" >> $L
