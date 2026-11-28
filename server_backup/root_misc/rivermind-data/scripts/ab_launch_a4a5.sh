#!/bin/bash
# 幂等启动器：run_remote.ps1 在连接被重置时会重试整条命令，必须保证不会起第二个 runner。
# 判定顺序：pidfile 存活 -> pgrep runner -> 都无才启动。
set -u

ROOT=/root/rivermind-data
PIDF=$ROOT/logs/.ab_A4A5.pid
RUNNER=$ROOT/scripts/ab_run_a4a5.sh
LOG=$ROOT/logs/ab_A4A5_run.log

mkdir -p "$ROOT/logs"

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
    echo "ALREADY_RUNNING pidfile_pid=$(cat "$PIDF")"
    exit 0
fi
if pgrep -f "ab_run_a4a5.sh" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING pgrep=$(pgrep -f ab_run_a4a5.sh | tr '\n' ' ')"
    exit 0
fi

# 目标目录若已存在（可能含旧 results.csv），改名备份而非删除，避免追加污染
for N in v2_A4_s0 v2_A5_s0; do
    D="$ROOT/MutilModel_3485988898/ResTest/$N"
    if [ -d "$D" ]; then
        B="${D}_bak_$(date +%m%d_%H%M%S)"
        mv "$D" "$B"
        echo "BACKUP $D -> $B"
    fi
done

setsid bash "$RUNNER" > "$ROOT/logs/ab_A4A5_launch.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDF"

echo "LAUNCHED pid=$PID"
echo "RUNNER=$RUNNER"
echo "LOG=$LOG"
echo "PLAN=A4(mask0.1) -> A5(mask0.2,start30)  epochs=100 batch=32 workers=4 seed=0"