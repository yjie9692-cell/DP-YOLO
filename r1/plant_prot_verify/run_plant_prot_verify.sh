#!/usr/bin/env bash
# Turnkey ~10-15 min no-retraining verification on idle RTX 4090:
#   (1) Real M_test tile timing (200 real canopy tiles, conf=0.25 & 0.001, FP32 & FP16)
#       + true end-to-end whole-photograph timing (10 real photos, tiling + predict + merge)
#   (2) M_val (66 original canopy source photos) whole-image merged evaluation at strides 819 vs. 922 px
#
# Run on AutoDL server:
#   bash /root/peanut_supp/r1/plant_prot_verify/run_plant_prot_verify.sh 2>&1 | tee /root/peanut_supp/r1/plant_prot_verify/verify.log

set -euo pipefail

PY=/root/miniconda3/envs/yolov12/bin/python
DIR=/root/peanut_supp/r1/plant_prot_verify
OUT=$DIR/results
mkdir -p "$OUT"
cd /root/yolov12

echo "=== [Check GPU Idle] $(date '+%F %T') ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv

echo ""
echo "=== [Exp 1] $(date '+%F %T') Real M_test tile timing (FP32 & FP16, conf=0.25 & 0.001) ==="
BENCH_MODELS=(
  "YOLO11m (trained)=/root/peanut_supp/runs/B_v11m_ciou_s0/weights/best.pt"
  "YOLOv12m (trained)=/root/peanut_supp/runs/B_v12m_ciou_s0/weights/best.pt"
  "DP-YOLO (CIoU)=/root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt"
  "DP-YOLO + P2 (custom)=/root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt"
)
$PY "$DIR/bench_real_tiles.py" \
  --models "${BENCH_MODELS[@]}" \
  --tile-dir /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test \
  --src-img-dir /root/peanut_supp/r1/src_test/images \
  --n-tiles 200 --imgsz 640 --iou 0.7 --device cuda:0 \
  --out-dir "$OUT"

echo ""
echo "=== [Exp 2] $(date '+%F %T') M_val (66 source photos) whole-image stride comparison (819 vs. 922 px) ==="
STRIDE_MODELS=(
  "DP-YOLO (CIoU)=/root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt"
  "DP-YOLO (custom)=/root/peanut_supp/runs/F_base_custom_s0/weights/best.pt"
  "DP-YOLO + P2 (CIoU)=/root/peanut_supp/runs/F_p2_ciou_s0/weights/best.pt"
  "DP-YOLO + P2 (custom)=/root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt"
  "YOLO11m=/root/peanut_supp/runs/B_v11m_ciou_s0/weights/best.pt"
  "YOLOv12m=/root/peanut_supp/runs/B_v12m_ciou_s0/weights/best.pt"
)
$PY "$DIR/eval_mval_stride.py" \
  --models "${STRIDE_MODELS[@]}" \
  --strides 819 922 \
  --m-val-labels /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/val \
  --src-test-images /root/peanut_supp/r1/src_test/images \
  --src-val-dir /root/peanut_supp/r1/src_val \
  --metrics-dir /root/peanut_supp/r1 \
  --device 0 \
  --out-dir "$OUT"

echo ""
echo "=== [DONE] $(date '+%F %T') Outputs ready in $OUT ==="
ls -lh "$OUT"
cat "$OUT/real_tile_bench.md"
echo ""
cat "$OUT/mval_fullimage_stride.md"
