#!/bin/bash
# S4：reliable fusion + **逐样本** RGB 半边屏蔽（scope=sample, p=0.5, 100 epoch）
#
# 目的：打破「融合头只读 RGB 半边」的伪融合。
#   证据链：A4(batch,p=0.1) / A5(batch,p=0.2,ep30 起) / S3(batch,p=0.2) 三轮均未破局；
#   诊断脚本 drop_rgb_term 探针显示 fuse 在失去 RGB 加性项后塌到 ~0.07（基准 0.70），
#   且 ir_only 对照同样塌陷 —— 说明融合头没有可用的 IR 通路。
#   逐 batch 口径 10%~20% 的力度不足：共享权重在多数 batch 上靠 RGB 即可压低 loss。
#   逐样本口径下同一 batch 内混有屏蔽/未屏蔽帧，融合头在同一次 forward 内必须同时
#   支持 RGB 与 IR，RGB 捷径无法专精。
#
# 验收（关键：不看 mAP，看探针）：
#   训练完后执行
#     python scripts/diag_fusion_attribution.py --mask-mode drop_rgb_term --also-ir-only ...
#   要求 fuse 在掩码下接近基准（而非塌到 0.07）。
#   若 both 帧 mAP 掉得太多，回退 p=0.3 重跑。
#
# 与 N0/S3 可比性：epochs=100 batch=32 seed=0 与基线一致（N0 best@ep96、S3 best@ep100，
#   都吃满了 LR 退火，故不可缩轮次）。
set -u

ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
DATA=$ROOT/uav_data_v2/data.yaml
LOG=$ROOT/logs/v2_S4_run.log
PIDF=$ROOT/logs/.s4.pid
NAME=v2_S4_s0

# 必须与 ab_run_a4a5.sh 一致地切到 $ROOT：yolo11n.pt 预训练权重就放在这里，
# cwd 不在 $ROOT 时 ultralytics 会去 GitHub 下载（实测 ~9 kB/s，白等十分钟），
# 而且那份下载件与 A4/A5 实际使用的初始化权重也就不是同一个来源了。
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
    --mm-fusion-rgb-mask 0.5 \
    --mm-fusion-rgb-mask-scope sample \
    > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDF"
# 让旧的 A4A5 启动器保持「已在运行」状态，避免误触发 A4+A5 重跑与目录改名备份
echo "$PID" > "$ROOT/logs/.ab_A4A5.pid"

echo "LAUNCHED pid=$PID"
echo "LOG=$LOG"
echo "PLAN=$NAME  scope=sample p=0.5 dfs=0.1  epochs=100 batch=32 seed=0"