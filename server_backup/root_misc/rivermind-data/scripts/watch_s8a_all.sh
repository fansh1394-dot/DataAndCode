#!/bin/bash
# S8a watchdog 启动器：ep10/ep30 体检（含止损）+ 训练后自动探针
set -u
ROOT=/root/rivermind-data
PY=/opt/conda/bin/python3
mkdir -p "$ROOT/logs"
start_one(){
  local name=$1 script=$2 pidf=$3 stdout=$4
  if [ -f "$pidf" ] && kill -0 "$(cat "$pidf" 2>/dev/null)" 2>/dev/null; then
      echo "$name ALREADY_RUNNING pidfile_pid=$(cat "$pidf")"; return 0
  fi
  cd "$ROOT" || return 1
  setsid "$PY" -u "$script" >> "$stdout" 2>&1 < /dev/null &
  echo "$!" > "$pidf"
  echo "$name LAUNCHED pid=$!  PIDF=$pidf"
}
start_one "ep-watch"   "$ROOT/scripts/watch_s8a_ep.py"   "$ROOT/logs/.s8a_watch.pid"      "$ROOT/logs/v2_S8a_ep_watch.stdout.log"
start_one "diag-watch" "$ROOT/scripts/watch_s8a_diag.py" "$ROOT/logs/.s8a_diag_watch.pid" "$ROOT/logs/v2_S8a_diag_watch.stdout.log"
