#!/bin/bash
# S5 里程碑看守启动器：到 ep10 / ep30 自动出一份 both 帧体检报告
#
# 报告落在  /root/rivermind-data/logs/v2_S5_ep_watch.log
# 产出标记  /root/rivermind-data/logs/.s5_watch_ep{10,30}.done  （防重复出报告）
#
# 幂等：pidfile 存活 -> pgrep 命中 -> 都无才启动（沿用 ab_launch_a4a5.sh 的约定）。
set -u

ROOT=/root/rivermind-data
PIDF=$ROOT/logs/.s5_watch.pid
PY=/opt/conda/bin/python3
SCRIPT=$ROOT/scripts/watch_s5_ep.py
STDOUT=$ROOT/logs/v2_S5_ep_watch.stdout.log

mkdir -p "$ROOT/logs"

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
    echo "ALREADY_RUNNING pidfile_pid=$(cat "$PIDF")"
    exit 0
fi
# 用方括号断字避免 pgrep -f 匹配到"启动器自身命令行"里的 watch_s5_ep.py 字样：
# 若直接写 pgrep -f watch_s5_ep.py，launcher 通过 bash -c 内联执行时会被自己匹配到，
# 导致误判 ALREADY_RUNNING 而永不真正拉起 watcher。
if pgrep -f "watch_s5_ep[.]py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING pgrep=$(pgrep -f "watch_s5_ep[.]py" | tr '\n' ' ')"
    exit 0
fi

cd "$ROOT" || exit 1
setsid "$PY" -u "$SCRIPT" >> "$STDOUT" 2>&1 < /dev/null &
echo "$!" > "$PIDF"
echo "LAUNCHED pid=$!  PIDF=$PIDF"
echo "REPORT=$ROOT/logs/v2_S5_ep_watch.log"
