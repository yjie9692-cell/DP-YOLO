#!/usr/bin/env bash
# Hands-free Scheme A pipeline (YOLO11m + official YOLOv12m under identical 300-epoch protocol):
#   Step 0: Extract authentic 3-level official_yolov12m.yaml from yolov12m.pt & preflight-test both models (5 s).
#   Step 1: Wait until M_base_ciou finishes and RTX 4090 is completely idle (free VRAM > 20,000 MiB x2).
#   Step 2: Run idle-GPU profile_benchmark.py (FP32 + FP16) on all 5 .pt checkpoints (~12 min, 100% exclusive GPU).
#   Step 3: Train YOLO11m (B_v11m_ciou_s0) then official YOLOv12m (B_v12m_ciou_s0) SEQUENTIALLY,
#           each full 300 ep on exclusive GPU (~11 h each, ~22.6 h total), each automatically followed
#           by M_test/S_test/Mixed_test + whole-image @819/@922 evaluation.
#           (Serial chosen: measured dual-process slowdown ~1.95x makes parallel no faster than serial.)
#
# Launch in background on AutoDL server:
#   nohup bash /root/peanut_supp/r1/scheme_a/run_scheme_a_v11_v12.sh > /root/peanut_supp/r1/scheme_a/pipeline.log 2>&1 &
# Monitor:
#   tail -f /root/peanut_supp/r1/scheme_a/pipeline.log

set -euo pipefail

PY=/root/miniconda3/envs/yolov12/bin/python
R1=/root/peanut_supp/r1
SA=$R1/scheme_a
cd /root/yolov12

echo "=== [Step 0] $(date '+%F %T') Preflight: extract official YOLOv12m yaml & verify YOLO11m/YOLOv12m ==="
$PY "$SA/extract_and_preflight_v11_v12.py" --v12-pt /root/yolov12/yolov12m.pt --out-dir "$SA"

echo ""
echo "=== [Step 1] $(date '+%F %T') Waiting for M_base_ciou to finish & GPU to become idle (>20000 MiB free x2) ==="
ok_streak=0
while [ $ok_streak -lt 2 ]; do
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  mbase_alive=$( (pgrep -f "M_base_ciou|lane_D2" || true) | wc -l | tr -d ' ' )
  echo "[$(date '+%F %T')] free_vram=${free_mb}MiB mbase_alive=${mbase_alive} streak=${ok_streak}"
  if [ "$free_mb" -ge 20000 ] && [ "$mbase_alive" -eq 0 ]; then
    ok_streak=$((ok_streak + 1))
  else
    ok_streak=0
  fi
  [ $ok_streak -lt 2 ] && sleep 60
done

echo ""
echo "=== [Step 2] $(date '+%F %T') GPU is 100% IDLE! Running exclusive RTX 4090 FPS benchmarks (FP32 + FP16) ==="
MODELS=(
  "YOLOv8m=/root/yolov12/yolov8m.pt"
  "YOLO11m=/root/yolov12/yolo11m.pt"
  "YOLOv12m=/root/yolov12/yolov12m.pt"
  "Three-level reference=/root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt"
  "DP-YOLO=/root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt"
)
$PY "$R1/profile_benchmark.py" --models "${MODELS[@]}" --imgsz 640 --batch 1 --warmup 50 --iters 200 \
  --out "$R1/profile_idle_fp32.csv"
$PY "$R1/profile_benchmark.py" --models "${MODELS[@]}" --imgsz 640 --batch 1 --warmup 50 --iters 200 --half \
  --out "$R1/profile_idle_fp16.csv"

echo ""
echo "=== [Step 3] $(date '+%F %T') Training YOLO11m then official YOLOv12m SEQUENTIALLY (300 ep, exclusive GPU) ==="
echo "  Serial chosen over parallel: measured dual-process slowdown ~1.95x means parallel saves no wall-clock time."

RC11=0
$PY "$SA/train_official_one.py" \
  --cfg yolo11m.yaml \
  --name B_v11m_ciou_s0 \
  --seed 0 --device 0 \
  --eval-out-dir "$SA" \
  > "$SA/log_B_v11m_ciou_s0.txt" 2>&1 || RC11=$?
echo "=== [Step 3a] $(date '+%F %T') YOLO11m finished rc=$RC11 ==="

RC12=0
$PY "$SA/train_official_one.py" \
  --cfg "$SA/official_yolov12m.yaml" \
  --name B_v12m_ciou_s0 \
  --seed 0 --device 0 \
  --eval-out-dir "$SA" \
  > "$SA/log_B_v12m_ciou_s0.txt" 2>&1 || RC12=$?

echo "=== [DONE] $(date '+%F %T') B_v11m_ciou_s0 rc=$RC11 | B_v12m_ciou_s0 rc=$RC12 ==="
ls -lh "$R1/profile_idle_fp32.csv" "$R1/profile_idle_fp16.csv" "$SA/"
