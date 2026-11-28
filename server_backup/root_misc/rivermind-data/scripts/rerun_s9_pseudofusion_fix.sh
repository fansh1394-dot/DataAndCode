#!/bin/bash
# ============================================================
# 伪融合根因修复版训练（B4-b）—— fp32 全精度（选项 A）
# 相比 S6a/S8a 的改动：
#   1. --mm-fuse-ir-label-on-mask true   ← 本次核心修复（mask 样本 fuse 头改用 IR 标签）
#   2. --mm-gate-reg-weight 0.1          ← P0 门控激活正则
#   3. --mm-fusion-rgb-mask 0.2 scope=sample
#   4. --amp false                       ← 关闭 AMP，fp32 训练，与历史 fp32 实验严格可比
#   5. --batch 32 + expandable_segments  ← 方案 A2：重启服务器已清除 4G 僵尸句柄，
#                                            现可用 24.2G > fp32 需求 19.6G，足够跑 batch32
# ============================================================
set -euo pipefail
PY=/opt/conda/envs/rivermind/bin/python
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898
DATA=/root/rivermind-data/uav_data_v2/data.yaml
NAME=v2_S9_fix_s0
LOG=/root/rivermind-data/logs/${NAME}_run.log

# 方案 A2：fp32 显存余量约 4.6G，开碎片整理进一步降低 OOM 风险
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /root/rivermind-data/logs
cd "$PROJ"

echo "===== 伪融合根因修复训练（fp32 全精度 / 方案 A2：batch32）====="
echo "名称: $NAME"
echo "核心修复: mm_fuse_ir_label_on_mask=true (mask 样本 fuse 头改用 IR 标签监督)"
echo "辅助: L_gate=0.1, dfs=0.1, mask=0.2(sample), w_fuse=2.0, AMP=OFF(fp32)"
echo "显存优化: batch=32 + PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
echo "启动: $(date)"

nohup "$PY" -u train_full.py \
  --route A --label-from dual --data "$DATA" \
  --epochs 100 --batch 32 --imgsz 640 --workers 4 --seed 0 --safe-augment \
  --config dual-fusion-gated --name "$NAME" \
  --amp false \
  --mm-dfs-weight 0.1 \
  --mm-dual-w-fuse 2.0 \
  --mm-gate-reg-weight 0.1 --mm-gate-reg-target 0.15 \
  --mm-fusion-rgb-mask 0.2 --mm-fusion-rgb-mask-scope sample \
  --mm-fuse-ir-label-on-mask true \
  > "$LOG" 2>&1 &
echo "PID=$!  LOG=$LOG"
