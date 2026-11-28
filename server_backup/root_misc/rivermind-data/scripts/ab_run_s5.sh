#!/bin/bash
# S5：reliable fusion + **逐样本** RGB 半边屏蔽（scope=sample, p=0.3, 100 epoch）
#
# 目的：在 S4（sample, p=0.5）证实「机制生效但力度过狠」之后，把屏蔽率降到 0.3，
#   检验 per-sample 口径能否在「咬住融合头」与「不伤 both 帧」之间取得平衡。
#
#   S4 结论（ep10/30/49 同 epoch 对照 N0/A4）：
#     - cls_loss_fuse 全程约为 N0 的 2 倍（ep49 仍 0.86 vs N0 0.42），到 59 轮未收敛；
#     - gain_over_rgb 全程为负（约 -0.005 ~ -0.008），为四个 arm 里最负；
#     - both/fuse < both/rgb（ep30 0.6891 vs 0.6970），融合头被拉偏；
#     → 机制生效（屏蔽确实咬住了融合头），但 p=0.5 逐样本掷签太狠，fuse 头学不出稳定表征。
#
# 本 arm 只改一个变量：p 0.5 -> 0.3，其余（scope/dfs/epochs/batch/seed/config）与 S4 完全一致，
#   以便与 S4(p=0.5,sample)、A4(p=0.1,batch) 共同构成一条干净的「屏蔽强度」对照曲线。
#
# 验收（关键：不看 mAP，看探针）：
#   训练完后执行
#     python scripts/diag_fusion_attribution.py --mask-mode drop_rgb_term --also-ir-only ...
#   要求 fuse 在掩码下接近基准（而非塌到 0.07），且 gain_over_rgb 回正到 +0.003 以上。
#
# 与 N0/S3 可比性：epochs=100 batch=32 seed=0 与基线一致（N0 best@ep96、S3 best@ep100，
#   都吃满了 LR 退火，故不可缩轮次）。
set -u

ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
DATA=$ROOT/uav_data_v2/data.yaml
LOG=$ROOT/logs/v2_S5_run.log
PIDF=$ROOT/logs/.s5.pid
NAME=v2_S5_s0

# 必须切到 $ROOT：yolo11n.pt 预训练权重就在这里，cwd 不在 $ROOT 时 ultralytics 会去
# GitHub 下载（实测 ~9 kB/s），且那份下载件与其余 arm 实际使用的初始化权重来源不一致。
cd "$ROOT" || exit 1
mkdir -p "$ROOT/logs"

# ---- 幂等：pidfile 存活 -> pgrep 命中 -> 才启动 ----
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
    echo "ALREADY_RUNNING pidfile_pid=$(cat "$PIDF")"
    exit 0
fi
if pgrep -f "name $NAME" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING pgrep=$(pgrep -f "name $NAME" | tr '\n' ' ')"
    exit 0
fi

# ---- 目标目录已存在则改名备份，避免 results.csv 追加污染 ----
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
    --config dual-fusion-reliable \
    --name "$NAME" \
    --mm-dfs-weight 0.1 \
    --mm-fusion-rgb-mask 0.3 \
    --mm-fusion-rgb-mask-scope sample \
    > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDF"
# 让旧的 A4A5 / S4 启动器保持「已在运行」状态，避免误触发重跑与目录改名备份
echo "$PID" > "$ROOT/logs/.ab_A4A5.pid"
echo "$PID" > "$ROOT/logs/.s4.pid"

echo "LAUNCHED pid=$PID"
echo "LOG=$LOG"
echo "PLAN=$NAME  scope=sample p=0.3 dfs=0.1  epochs=100 batch=32 seed=0"
