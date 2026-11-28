#!/bin/bash
# 查证：训练/守护进程是否已脱离 SSH 会话（断网是否会传导到远端训练）。
set -u
echo "=============== 1) 训练进程树与脱离状态 ==============="
# PGID/SID/TTY 是关键：TTY 为 '?' 且 PPID=1 表示已完全脱离终端
ps -eo pid,ppid,pgid,sid,tty,stat,etime,cmd 2>/dev/null \
  | grep -E "train_full\.py" | grep -v grep | head -4

echo
echo "=============== 2) 关键 pid 单独取证 ==============="
for P in $(pgrep -f "train_full.py.*--name v2_S3_s0" | head -1); do
    echo "-- 主训练 pid=$P --"
    ps -o pid,ppid,pgid,sid,tty,stat,etime,args -p "$P" 2>&1
    echo "  PPID=$(awk '{print $4}' /proc/$P/stat 2>/dev/null)  (1 = 已被 init 收养)"
    echo "  会话号SID=$(ps -o sid= -p "$P" 2>/dev/null | tr -d ' ')"
    echo "  控制终端TTY=$(ps -o tty= -p "$P" 2>/dev/null | tr -d ' ')  ( ? = 无终端)"
    echo "  proc 启动时间: $(stat -c %y /proc/$P 2>/dev/null)"
done

echo
echo "=============== 3) 是否存在 tmux / screen / nohup 包装 ==============="
pgrep -a tmux 2>/dev/null | head -5 || echo "无 tmux"
pgrep -a screen 2>/dev/null | head -5 || echo "无 screen"

echo
echo "=============== 4) 当前有几个 sshd 会话（我的连接）==============="
pgrep -a sshd 2>/dev/null | head -10

echo
echo "=============== 5) 训练启动方式（从 cmdline 反查）==============="
P=$(pgrep -f "train_full.py.*--name v2_S3_s0" | head -1)
echo "cmdline:"
tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null; echo
echo "cwd: $(readlink /proc/$P/cwd 2>/dev/null)"
echo "stdout 指向: $(readlink /proc/$P/fd/1 2>/dev/null)"
echo "stderr 指向: $(readlink /proc/$P/fd/2 2>/dev/null)"
echo "stdin  指向: $(readlink /proc/$P/fd/0 2>/dev/null)"

echo
echo "=============== 6) 守护进程脱离状态 ==============="
PIDF=/root/rivermind-data/logs/.watch_S3.pid
if [ -f "$PIDF" ]; then
    WP=$(cat "$PIDF")
    ps -o pid,ppid,pgid,sid,tty,stat,etime,args -p "$WP" 2>&1
    echo "  stdout 指向: $(readlink /proc/$WP/fd/1 2>/dev/null)"
    echo "  stdin  指向: $(readlink /proc/$WP/fd/0 2>/dev/null)"
fi

echo
echo "=============== 7) 训练是否仍在推进（两次采样）==============="
RUN=/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0
R1=$(wc -l < "$RUN/results.csv")
T1=$(date +%s)
sleep 20
R2=$(wc -l < "$RUN/results.csv")
T2=$(date +%s)
echo "20s 内 results.csv: $R1 -> $R2 行（增加 $((R2-R1))）"
echo "best.pt mtime: $(stat -c %y "$RUN/weights/best.pt" 2>/dev/null)"
echo "GPU: $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>&1)"

echo
echo "=============== 8) 是否有 systemd 接管（服务器重启后自恢复？）==============="
systemctl list-units --type=service --state=running 2>/dev/null | grep -iE "rivermind|train|yolo" | head -5 || echo "无相关 systemd 服务（训练不会被 systemd 自动拉起）"
