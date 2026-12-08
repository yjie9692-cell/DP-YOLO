#!/bin/bash
# Run the two R3 scripts (plot_fig12_with_gt.py, profile_benchmark.py) unchanged,
# only substituting this project's real paths.
set -u
cd /root/peanut_supp/r1 || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
exec >> figs.log 2>&1
echo "==================== start $(date '+%F %T') ===================="

IMG=/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test
LBL=/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test

# pick one test image per disease class (first tile whose label contains that class)
PICK=""
for c in 0 1 2; do
    f=$(grep -l "^$c " "$LBL"/*.txt 2>/dev/null | head -1)
    stem=$(basename "$f" .txt)
    img="$IMG/$stem.jpg"
    [ -f "$img" ] || img="$IMG/$stem.png"
    echo "class $c -> $img"
    PICK="$PICK $img"
done

echo "--- Fig.12 with GT ---"
$PY plot_fig12_with_gt.py \
    --images $PICK \
    --labels-dir "$LBL" \
    --row-names "Leaf spot" "Leaf scorch" "Rust" \
    --models \
      "Three-level+CIoU=/root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt" \
      "P2+CIoU=/root/peanut_supp/runs/F_p2_ciou_s0/weights/best.pt" \
      "Three-level+Custom=/root/peanut_supp/runs/F_base_custom_s0/weights/best.pt" \
      "DP-YOLO=/root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt" \
    --gt-col --conf 0.25 --out Fig12_with_GT.png

echo "--- profile benchmark ---"
mkdir -p results
$PY profile_benchmark.py \
    --models \
      "YOLOv8m=/root/yolov12/yolov8m.pt" \
      "YOLO11m=/root/yolov12/yolo11m.pt" \
      "YOLOv12m=/root/yolov12/ultralytics/cfg/models/v12/yolov12.yaml" \
      "Three-level reference=/root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt" \
      "DP-YOLO=/root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt" \
    --imgsz 640 --batch 1 --warmup 30 --iters 100 --out results/profile_benchmark.csv

echo "--- outputs ---"
ls -la Fig12_with_GT.png results/profile_benchmark.csv 2>/dev/null
echo "==================== done $(date '+%F %T') ===================="
