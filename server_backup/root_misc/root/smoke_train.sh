#!/bin/bash
# 端到端就绪预测试：用官方入口 train_full.py 跑 2-epoch 冒烟
# 目的：验证数据加载→双流建模→损失(含 C1 L_gate)→反传→验证→出 best.pt 全链路
set +e
PY=/opt/conda/envs/rivermind/bin/python
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898
cd "$PROJ" || exit 1

# 小数据子集：复用已有 smoke 数据集（若在），否则用全量但只跑 2 epoch
SMOKE=/root/rivermind-data/uav_data_v2_smoke
if [ -f "$SMOKE/data.yaml" ]; then
  DATA="$SMOKE/data.yaml"
  echo "使用已有 smoke 数据集: $DATA"
else
  DATA=/root/rivermind-data/uav_data_v2/data.yaml
  echo "未找到 smoke 数据集，使用全量: $DATA"
fi

echo "=== 启动 train_full.py 冒烟 (2 epochs, batch 4, imgsz 320) ==="
"$PY" train_full.py \
  --route A --label-from dual --data "$DATA" \
  --epochs 2 --batch 4 --imgsz 320 --workers 2 --seed 0 --safe-augment \
  --config dual-fusion-gated --name _envcheck_S8_smoke \
  --mm-dfs-weight 0.1 --mm-gate-reg-weight 0.1 --mm-dual-w-fuse 2.0 \
  --mm-fusion-rgb-mask 0.2 2>&1 | tail -80
echo "TRAIN_SMOKE_EXIT=$?"
