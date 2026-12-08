#!/bin/bash
# Lane B3 -- 补跑因 spec 缺失而秒退的两个 P2+custom seed。
#
# 失败原因（2026-12-05 23:04）：lane_B2.sh 用 run_one.py 直接调用，
# 但 F_p2_custom_s1/s2 的 spec 从未生成过（spec 只有 run_matrix 的训练分支才写）。
# 这里等 GPU 有空位再跑，避免和现有两路抢显存 OOM。
#
# 开闸条件（必须全部满足）：
#   a) A 道 shell（lane_A.sh）已退出 —— 用进程存在性判断，避免两个 run 交接时
#      显存短暂空出的窗口被误判成"有空位"（会导致三路并行 OOM）
#   b) 当前空闲显存 >= 9000 MiB，且连续两次检查都满足（再稳一手）
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
LOG=/root/peanut_supp/log_laneB3.txt

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "lane B3 waiting for a free GPU slot"
prev=0
for i in $(seq 1 720); do          # 最多等 60 h（5 min 一次）
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    a_done=0; [ -f results/runs/M_p2_ciou_s0.json ] && a_done=1
    a_alive=0; pgrep -f 'lane_A\.sh' > /dev/null && a_alive=1
    if [ "${free:-0}" -ge 9000 ] && [ "$prev" -ge 9000 ] && [ "$a_alive" = 0 ] && [ "$a_done" = 1 ]; then
        log "gate open: free=${free}MiB prev=${prev} a_done=$a_done a_alive=$a_alive"
        break
    fi
    [ $((i % 12)) -eq 0 ] && log "still waiting: free=${free}MiB prev=${prev} a_done=$a_done a_alive=$a_alive"
    prev=$free
    sleep 300
done

for arm in F_p2_custom_s1 F_p2_custom_s2; do
    log ">>> $arm"
    "$PY" run_one.py "results/specs/$arm.json" >> "$LOG" 2>&1
    rc=$?
    log "<<< $arm rc=$rc"
    if [ $rc -ne 0 ]; then
        log "!!! $arm failed"
    fi
done
log "lane B3 complete"
