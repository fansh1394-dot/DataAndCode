#!/bin/bash
# S8a：B4-a —— 门控融合 + 逐样本 drop-RGB（p=0.2）+ 加强 fuse 头权重（2.0）
#
# 动机（见 docs/B4修正方案_避免S7同类的无效修改.md）：
#   S7（B3：drop-RGB + fuse←ir 弱 teacher 蒸馏）失败，机理是
#     (i) 用弱 ir 头(0.64)教强 fuse 头(0.71) -> 向下蒸馏，压低融合头上限；
#     (ii) fuse/ir 两坐标系响应空间不对齐 -> 监督本身错误。
#   B4-a 去掉错误蒸馏，只做一件事：在 drop-RGB 制造"只能靠 IR"的条件下，
#   **加强融合分支的真实标签监督**（--mm-dual-w-fuse 1.0 -> 2.0），
#   让"用 IR 拟合 RGB 框"成为高权重必答题。零 teacher，无约束 I/II 风险。
#
# 与 S5（reliable 凸组合 + p=0.3，w_fuse=1.0）的差异：
#   gated 算子 + p=0.2 + w_fuse=2.0（三个变量，但主检验项是"加强监督是否有效"）。
# 与 S7 的差异：去掉 distill，加 w_fuse。
#
# 止损线：ep30 时若 both/fuse 落后 S6a 超 0.015 且 gain_over_rgb 仍为负 -> 判负停止。
set -u

ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
DATA=$ROOT/uav_data_v2/data.yaml
LOG=$ROOT/logs/v2_S8a_run.log
PIDF=$ROOT/logs/.s8a.pid
NAME=v2_S8a_s0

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
    --mm-dual-w-fuse 2.0 \
    --mm-fusion-rgb-mask 0.2 --mm-fusion-rgb-mask-scope sample \
    > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDF"
echo "$PID" > "$ROOT/logs/.ab_A4A5.pid"
echo "$PID" > "$ROOT/logs/.s4.pid"

echo "LAUNCHED pid=$PID"
echo "LOG=$LOG"
echo "PLAN=$NAME  config=gated  drop-RGB p=0.2 sample  w_fuse=2.0  dfs=0.1  epochs=100 batch=32 seed=0  NO distill"
