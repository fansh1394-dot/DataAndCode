#!/bin/bash
# 2-epoch 冒烟：确认 dual_loss.py 改动不破坏训练，且 L_gate 生效
set +e
PY=/opt/conda/envs/rivermind/bin/python
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898
DATA=/root/rivermind-data/uav_data_v2_smoke/data.yaml
cd "$PROJ"
NO_ALBUMENTATIONS_UPDATE=1 timeout 1200 "$PY" train_full.py \
  --route A --label-from dual --data "$DATA" \
  --epochs 2 --batch 4 --imgsz 320 --workers 2 --seed 0 --safe-augment \
  --config dual-fusion-gated --name _smoke_S8a_fix \
  --mm-dfs-weight 0.1 --mm-dual-w-fuse 2.0 \
  --mm-gate-reg-weight 0.1 --mm-gate-reg-target 0.15 \
  --mm-fusion-rgb-mask 0.2 --mm-fusion-rgb-mask-scope sample \
  > /root/smoke_s8a_fix.log 2>&1
echo "SMOKE_EXIT=$?"
echo "=== 关键行 ==="
grep -E "gate_reg_weight|DualHeadFusionCriterion|branches=|训练完成|Error|Traceback|best.pt" /root/smoke_s8a_fix.log | head -20
echo "=== results.csv ==="
cat /root/rivermind-data/MutilModel_3485988898/ResTest/_smoke_S8a_fix/results.csv 2>/dev/null | cut -d, -f1,7,8,30,35
