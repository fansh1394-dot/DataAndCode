#!/bin/bash
# 精简查证：训练会话首进程是谁 + 是否与 sshd 会话有血缘关系。
set -u
echo "### 训练主进程 491229 的会话首进程 94237 ###"
ps -o pid,ppid,sid,tty,stat,lstart,args -p 94237 2>&1 | cut -c1-160
echo "cmdline: $(tr '\0' ' ' < /proc/94237/cmdline 2>/dev/null | cut -c1-140)"
echo "stdin:   $(readlink /proc/94237/fd/0 2>/dev/null)"
echo "stdout:  $(readlink /proc/94237/fd/1 2>/dev/null)"
echo "stderr:  $(readlink /proc/94237/fd/2 2>/dev/null)"

echo
echo "### 祖先链（从训练往上追）###"
P=491229
for i in 1 2 3 4 5 6 7; do
    [ -d "/proc/$P" ] || break
    PP=$(awk '{print $4}' /proc/$P/stat 2>/dev/null)
    C=$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null | cut -c1-80)
    echo "  pid=$P  ppid=$PP  sid=$(ps -o sid= -p $P 2>/dev/null | tr -d ' ')  tty=$(ps -o tty= -p $P 2>/dev/null | tr -d ' ')  cmd=$C"
    [ "$P" = "1" ] && break
    [ -z "$PP" ] || [ "$PP" = "0" ] && break
    P=$PP
done

echo
echo "### 判定 ###"
PPID_TRAIN=$(awk '{print $4}' /proc/491229/stat)
if [ "$PPID_TRAIN" = "94237" ]; then
    OWNER_CMD=$(tr '\0' ' ' < /proc/94237/cmdline 2>/dev/null | cut -c1-60)
    echo "训练 ppid = 94237 (会话首进程)"
    echo "94237 的命令 = $OWNER_CMD"
    echo "94237 tty   = $(ps -o tty= -p 94237 2>/dev/null | tr -d ' ')"
fi
echo
echo "### 该会话是否来自 sshd ###"
SID_OWNER=$(ps -o pid=,cmd= -p 94237 2>/dev/null)
echo "$SID_OWNER" | grep -qi sshd && echo "⚠ 会话首进程是 sshd（断网有风险）" || echo "✔ 会话首进程不是 sshd（与 SSH 无血缘）"
