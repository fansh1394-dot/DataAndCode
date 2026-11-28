#!/bin/bash
# S4 里程碑看守启动器：到 ep10 / ep30 自动出一份 both 帧体检报告
#
# 报告落在  /root/rivermind-data/logs/v2_S4_ep_watch.log
# 产出标记  /root/rivermind-data/logs/.s4_watch_ep{10,30}.done  （防重复出报告）
#
# 幂等：pidfile 存活 -> pgrep 命中 -> 都无才启动（沿用 ab_launch_a4a5.sh 的约定）。
set -u

ROOT=/root/rivermind-data
PIDF=$ROOT/logs/.s4_watch.pid
PY=/opt/conda/bin/python3
SCRIPT=$ROOT/scripts/watch_s4_ep.py
STDOUT=$ROOT/logs/v2_S4_ep_watch.stdout.log

mkdir -p "$ROOT/logs"

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
    echo "ALREADY_RUNNING pidfile_pid=$(cat "$PIDF")"
    exit 0
fi
if pgrep -f "watch_s4_ep.py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING pgrep=$(pgrep -f watch_s4_ep.py | tr '\n' ' ')"
    exit 0
fi

cd "$ROOT" || exit 1
setsid "$PY" -u "$SCRIPT" >> "$STDOUT" 2>&1 < /dev/null &
echo "$!" > "$PIDF"
echo "LAUNCHED pid=$!  PIDF=$PIDF"
echo "REPORT=$ROOT/logs/v2_S4_ep_watch.log"