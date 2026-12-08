#!/bin/bash
# Wait for Tier 1 (factorial, 12 runs) to finish, then run the two tables that are
# still missing: (a) loss comparison GIoU/DIoU/WIoU-v3 vs CIoU/custom  [reviewer C5]
# (b) M-only parameter-matched cells                                   [reviewer C7]
cd /root/peanut_supp || exit 1
PY=/root/miniconda3/envs/yolov12/bin/python
LOG=/root/peanut_supp/log_batch2.txt
: > $LOG
while pgrep -f 'run_matrix.py --tier 1' > /dev/null 2>&1; do sleep 120; done
echo "[$(date '+%F %T')] tier1 done, starting batch2" >> $LOG
for arm in L_p2_giou L_p2_diou L_p2_wiou3 M_base_ciou M_p2_ciou; do
  echo "[$(date '+%F %T')] >>> $arm" >> $LOG
  $PY -u run_matrix.py --groups loss monly --only $arm --seeds 0 --epochs 300 --device 0 >> $LOG 2>&1
  echo "[$(date '+%F %T')] <<< $arm exit=$?" >> $LOG
done
echo "[$(date '+%F %T')] batch2 ALL DONE" >> $LOG
