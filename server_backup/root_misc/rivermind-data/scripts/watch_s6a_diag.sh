#!/bin/bash
# S6a 训练后探针看守启动器：训练结束自动跑 drop_rgb_term（判据①）
set -u
ROOT=/root/rivermind-data
PIDF=$ROOT/logs/.s6a_diag_watch.pid
PY=/opt/conda/bin/python3
SCRIPT=$ROOT/scripts/watch_s6a_diag.py
STDOUT=$ROOT/logs/v2_S6a_diag_watch.stdout.log
mkdir -p "$ROOT/logs"
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
    echo "ALREADY_RUNNING pidfile_pid=$(cat "$PIDF")"; exit 0
fi
if pgrep -f "watch_s6a_diag[.]py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING pgrep=$(pgrep -f "watch_s6a_diag[.]py" | tr '\n' ' ')"; exit 0
fi
cd "$ROOT" || exit 1
setsid "$PY" -u "$SCRIPT" >> "$STDOUT" 2>&1 < /dev/null &
echo "$!" > "$PIDF"
echo "LAUNCHED pid=$!  PIDF=$PIDF"
