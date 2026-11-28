#!/bin/bash
# 顺序补跑 N0 与 S4 的融合归因诊断（单卡串行，避免争抢）
# 与 S5 完全同口径：--mask-mode drop_rgb_term --also-ir-only
set -u
RF=/root/rivermind-data
PY=/opt/conda/bin/python3
SC=$RF/scripts/diag_fusion_attribution.py
DATA=$RF/uav_data_v2/data.yaml
cd $RF/MutilModel_3485988898 || exit 1

run(){
  a=$1
  echo "=== START $a $(date) ==="
  $PY -u $SC \
    --weights $RF/MutilModel_3485988898/ResTest/$a/weights/best.pt \
    --data $DATA --imgsz 640 --batch 32 --workers 4 --device 0 \
    --mask-mode drop_rgb_term --also-ir-only \
    --out $RF/logs/diag_${a}.json \
    > $RF/logs/diag_${a}.log 2>&1
  echo "=== DONE $a rc=$? $(date) ==="
}

run v2_N0_s0
run v2_S4_s0
echo "ALL_DONE"
