#!/usr/bin/env bash
# Safe evening tasks that can run alongside M_base_ciou (~3-5 min total, <2 GiB VRAM).
# Usage on AutoDL server:
#   bash /root/peanut_supp/r1/run_evening_tasks.sh
set -euo pipefail

PY=/root/miniconda3/envs/yolov12/bin/python
R1=/root/peanut_supp/r1
RUNS=/root/peanut_supp/runs

echo "=== [1/2] Whole-image merged eval: F_base_ciou_s0 at stride 922 (604-box GT) ==="
$PY $R1/eval_fullimage.py \
  --weights "$RUNS/F_base_ciou_s0/weights/best.pt" \
  --src-images "$R1/src_test/images" \
  --src-labels "$R1/src_test/labels" \
  --stride 922 \
  --classes 0 1 2 \
  --tag base3_ciou_s0 \
  --out "$R1/fullimage_base3_ciou_922.csv"

echo ""
echo "=== [2/2] Generate verified Fig. 13 EigenCAM (3 classes + 1 real failure case) ==="
$PY $R1/plot_fig13_eigencam.py \
  --base-weights "$RUNS/F_base_ciou_s0/weights/best.pt" \
  --p2-weights   "$RUNS/F_p2_custom_s0/weights/best.pt" \
  --images-dir   /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test \
  --labels-dir   /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test \
  --device cuda:0 \
  --out-dir "$R1/fig13_out"

echo ""
echo "=== DONE! Outputs: ==="
ls -lh "$R1/fullimage_base3_ciou_922.csv" "$R1/fig13_out/"
