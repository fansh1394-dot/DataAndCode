#!/bin/bash
# S6a：改动 A —— 显式门控融合（GatedReliabilityFusion, base=rgb, gate=channel）
#
# 目的：在 S5（reliable 凸组合 + sample 屏蔽 p=0.3）证实「伪融合只是被掩盖」之后，
#   直接把融合算子从 convex（w0*rgb+w1*ir, w0+w1=1）换成残差 gated（base + g*(ir-rgb)），
#   检验结构改动能否真正让融合「用上 IR」。
#
# 与 S5/reliable 的唯一差异：三个融合节点的模块类型
#   yolo11n-mm-dual-fusion-reliable.yaml  -> ReliabilityAwareFusion（凸组合）
#   yolo11n-mm-dual-fusion-gated.yaml     -> GatedReliabilityFusion（门控残差）
# 骨干/neck/四个检测头/损失/超参完全一致（100 epoch, batch 32, seed 0, safe-augment）。
#
# 本 arm **不开** RGB 屏蔽（隔离改动 A 单独效果，不与屏蔽混淆）：
#   对照链：N0(基线) | S5(凸组合+屏蔽) | S6a(门控，无屏蔽)
#
# 验收（训练完看探针，不看主 mAP）：
#   python diag_fusion_attribution.py --weights .../v2_S6a_s0/weights/best.pt \
#       --data /root/rivermind-data/uav_data_v2/data.yaml --mask-mode drop_rgb_term --also-ir-only
#   判据①：drop_rgb_term 后 fuse 下降 < 0.15（S5 为 −0.56）
#   同时读门控诊断 last_gate_mean：若长期趋近 0，说明门控退化（没用 IR）。
set -u

ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
DATA=$ROOT/uav_data_v2/data.yaml
LOG=$ROOT/logs/v2_S6a_run.log
PIDF=$ROOT/logs/.s6a.pid
NAME=v2_S6a_s0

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
    > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDF"
echo "$PID" > "$ROOT/logs/.ab_A4A5.pid"
echo "$PID" > "$ROOT/logs/.s4.pid"

echo "LAUNCHED pid=$PID"
echo "LOG=$LOG"
echo "PLAN=$NAME  config=dual-fusion-gated (base=rgb,gate=channel)  dfs=0.1  epochs=100 batch=32 seed=0  NO rgb-mask"
