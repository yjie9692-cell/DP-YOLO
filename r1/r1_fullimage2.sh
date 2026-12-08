#!/bin/bash
# Re-run the whole-image evaluation after fixing the Rust class name mapping.
set -u
cd /root/peanut_supp/r1 || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
exec >> run2.log 2>&1
echo "==================== start $(date '+%F %T') ===================="
rm -f src_test/labels/*.txt src_test/.done
$PY build_src_test.py
echo "--- label class counts ---"
cut -d' ' -f1 src_test/labels/*.txt | sort | uniq -c
W_P2C=/root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt
W_B3=/root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt
W_P2I=/root/peanut_supp/runs/F_p2_ciou_s0/weights/best.pt
for s in 1024 922 819 717; do
    echo ">>> stride $s"
    $PY eval_fullimage.py --weights "$W_P2C" --src-images src_test/images --src-labels src_test/labels \
        --stride "$s" --classes 0 1 2 --tag P2custom_s0 --out results/fullimage_stride_v2.csv
done
$PY eval_fullimage.py --weights "$W_B3" --src-images src_test/images --src-labels src_test/labels \
    --stride 819 --classes 0 1 2 --tag base3_ciou_s0 --out results/fullimage_stride_v2.csv
$PY eval_fullimage.py --weights "$W_P2I" --src-images src_test/images --src-labels src_test/labels \
    --stride 819 --classes 0 1 2 --tag P2ciou_s0 --out results/fullimage_stride_v2.csv
echo "==================== done $(date '+%F %T') ===================="
