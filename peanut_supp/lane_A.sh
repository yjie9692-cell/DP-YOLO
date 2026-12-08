#!/bin/bash
# Lane A -- heavy P2 arms + loss comparison + M-only DP-YOLO cell
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
L=/root/peanut_supp/log_laneA.txt
run() { echo "[$(date '+%F %T')] >>> $*" >> $L; $PY -u run_matrix.py --device 0 --epochs 300 "$@" >> $L 2>&1; }
: > $L
run --groups factorial --only F_p2_ciou --seeds 0,1,2
run --groups factorial --only F_p2_custom_s0 --seeds 0
run --groups loss --only L_p2_giou --seeds 0
run --groups loss --only L_p2_diou --seeds 0
run --groups loss --only L_p2_wiou3 --seeds 0
run --groups monly --only M_p2_ciou --seeds 0
echo "[$(date '+%F %T')] LANE A DONE" >> $L
