#!/bin/bash
# S7 watchdog 启动器：ep10/ep30 体检 + 训练后自动探针（两个独立看守）
set -u
ROOT=/root/rivermind-data
PY=/opt/conda/bin/python3
mkdir -p "$ROOT/logs"

start_one(){
  local name=$1 script=$2 pidf=$3 stdout=$4
  if [ -f "$pidf" ] && kill -0 "$(cat "$pidf" 2>/dev/null)" 2>/dev/null; then
      echo "$name ALREADY_RUNNING pidfile_pid=$(cat "$pidf")"; return 0
  fi
  if pgrep -f "$(basename "$script" | sed 's/\./_/')" >/dev/null 2>&1; then
      echo "$name ALREADY_RUNNING pgrep"; return 0
  fi
  cd "$ROOT" || return 1
  setsid "$PY" -u "$script" >> "$stdout" 2>&1 < /dev/null &
  echo "$!" > "$pidf"
  echo "$name LAUNCHED pid=$!  PIDF=$pidf"
}

start_one "ep-watch"   "$ROOT/scripts/watch_s7_ep.py"   "$ROOT/logs/.s7_watch.pid"      "$ROOT/logs/v2_S7_ep_watch.stdout.log"
start_one "diag-watch" "$ROOT/scripts/watch_s7_diag.py" "$ROOT/logs/.s7_diag_watch.pid" "$ROOT/logs/v2_S7_diag_watch.stdout.log"
