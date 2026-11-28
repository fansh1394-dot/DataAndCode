#!/bin/bash
# S7：B3 —— 门控融合 + 逐样本 drop-RGB（p=0.2）+ fuse←ir 蒸馏（权重 1.0）
#
# 动机链（均为本项目的因果实验证据）：
#   1. S6a（仅换门控算子）探针证明 drop_rgb_term 下 fuse 仍塌到 ~0 -> 换算子不足以治伪融合；
#   2. diag_ir_decodability.py：融合颈 IR 半边特征的目标信息**线性可解码**（AUC=0.97），
#      证明信息在、只是 fuse 头没被监督去用 -> 根因是「监督缺失」而非「特征不可用」；
#   3. B3 遂把「用 IR」变成显式优化目标：在 RGB 半边被屏蔽的 batch 上，强制 fuse 头
#      的分类响应向 ir 头对齐（drop-RGB 制造"只能靠 IR"的条件，蒸馏提供梯度）。
#
# 与 S5（纯 drop-RGB，p=0.3，无蒸馏）的唯一差异：多一项 fuse←ir 蒸馏监督；
# 与 S6a（门控，无屏蔽）的差异：加了 drop-RGB + 蒸馏。故 S7 可直接与两者对照。
#
# 力度取温和值 p=0.2（S5 的 p=0.5 曾把 fuse 压死，-0.56；避免重演）。
#
# 验收（训练后用 diag_fusion_attribution.py 探针，不看主 mAP）：
#   判据①：drop_rgb_term 后 fuse 下降 < 0.15（S6a 为 −0.71，S5 为 −0.56）
#   若下降到 0.2~0.4（明显改善但未达标）-> B3 有效但力度/机制需再调。
set -u

ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
DATA=$ROOT/uav_data_v2/data.yaml
LOG=$ROOT/logs/v2_S7_run.log
PIDF=$ROOT/logs/.s7.pid
NAME=v2_S7_s0

cd "$ROOT" || exit 1
mkdir -p "$ROOT/logs"

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
    echo "ALREADY_RUNNING pidfile_pid=$(cat "$PIDF")"; exit 0
fi
if pgrep -f "name $NAME" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING pgrep=$(pgrep -f "name $NAME" | tr '\n' ' ')"; exit 0
fi

D="$PROJ/ResTest/$NAME"
if [ -d "$D" ]; then
    mv "$D" "${D}_bak_$(date +%m%d_%H%M%S)"
    echo "BACKUP $D"
fi

setsid "$PY" -u "$PROJ/train_full.py" \
    --route A --label-from dual \
    --data "$DATA" \
    --epochs 100 --batch 32 --imgsz 640 --workers 4 \
    --seed 0 --safe-augment \
    --config dual-fusion-gated \
    --name "$NAME" \
    --mm-dfs-weight 0.1 \
    --mm-fusion-rgb-mask 0.2 --mm-fusion-rgb-mask-scope sample \
    --mm-dual-w-fuse-ir-distill 1.0 \
    > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDF"
echo "$PID" > "$ROOT/logs/.ab_A4A5.pid"
echo "$PID" > "$ROOT/logs/.s4.pid"

echo "LAUNCHED pid=$PID"
echo "LOG=$LOG"
echo "PLAN=$NAME  config=gated  drop-RGB p=0.2 sample  distill=1.0  dfs=0.1  epochs=100 batch=32 seed=0"
