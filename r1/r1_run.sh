#!/bin/bash
# R1 analysis queue: size-stratified AP + whole-image (merged-tile) stride study.
# Training is still running on the same GPU, so batch is capped at 8 and the jobs run
# sequentially; nothing here trains a model or overwrites training artefacts.
set -u
cd /root/peanut_supp/r1 || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
exec >> run.log 2>&1

echo "==================== start $(date '+%F %T') ===================="

M_IMG=/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test
M_LBL=/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test
S_IMG=/root/autodl-tmp/Peanut_YOLO_Ready/S_domain/images/test
S_LBL=/root/autodl-tmp/Peanut_YOLO_Ready/S_domain/labels/test

mkdir -p results

if [ ! -f src_test/.done ]; then
    $PY build_src_test.py && touch src_test/.done || echo "!!! build_src_test FAILED"
fi

echo "--- metrics_coco self-test (expect 100.0 everywhere) ---"
$PY metrics_coco.py

W_P2C=/root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt
W_B3=/root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt
W_P2I=/root/peanut_supp/runs/F_p2_ciou_s0/weights/best.pt

echo "--- size-stratified AP on tile / single-leaf test sets ---"
for w in "$W_P2C" "$W_B3"; do
    [ -f "$w" ] || { echo "missing $w"; continue; }
    n=$(basename "$(dirname "$(dirname "$w")")")
    echo ">>> $n / M_test"
    $PY eval_size_strat.py --weights "$w" --images "$M_IMG" --labels "$M_LBL" \
        --classes 0 1 2 --batch 8 --tag "${n}_M" --out results/size_strat.csv
    echo ">>> $n / S_test"
    $PY eval_size_strat.py --weights "$w" --images "$S_IMG" --labels "$S_LBL" \
        --classes 0 1 2 --batch 8 --tag "${n}_S" --out results/size_strat.csv
done

echo "--- whole-image merged evaluation, inference-stride study (DP-YOLO seed 0) ---"
for s in 1024 922 819 717; do
    echo ">>> stride $s"
    $PY eval_fullimage.py --weights "$W_P2C" --src-images src_test/images --src-labels src_test/labels \
        --stride "$s" --classes 0 1 2 --tag P2custom_s0 --out results/fullimage_stride.csv
done

echo "--- whole-image merged evaluation at the training stride (two controls) ---"
$PY eval_fullimage.py --weights "$W_B3" --src-images src_test/images --src-labels src_test/labels \
    --stride 819 --classes 0 1 2 --tag base3_ciou_s0 --out results/fullimage_stride.csv
$PY eval_fullimage.py --weights "$W_P2I" --src-images src_test/images --src-labels src_test/labels \
    --stride 819 --classes 0 1 2 --tag P2ciou_s0 --out results/fullimage_stride.csv

echo "==================== done $(date '+%F %T') ===================="
