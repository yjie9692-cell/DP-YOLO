#!/bin/bash
# Complete the 2x2 full-image ablation: add the missing Three-level + custom run,
# at both the training stride (819) and the stride that performed best (922).
set -u
cd /root/peanut_supp/r1 || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
exec >> basecustom.log 2>&1
echo "==================== start $(date '+%F %T') ===================="

W=/root/peanut_supp/runs/F_base_custom_s0/weights/best.pt
[ -f "$W" ] || { echo "missing $W"; exit 1; }

for s in 819 922; do
    echo ">>> Three-level+custom  stride $s"
    $PY eval_fullimage.py --weights "$W" --src-images src_test/images --src-labels src_test/labels \
        --stride "$s" --classes 0 1 2 --tag base3_custom_s0 --out results/fullimage_stride.csv
done

echo "==================== done $(date '+%F %T') ===================="
