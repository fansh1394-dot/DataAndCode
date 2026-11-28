#!/bin/bash
# 决定性查证：训练所在会话的首进程（SID=94237）是什么？是否与 SSH 会话无关？
set -u
echo "=============== 1) 会话首进程 94237 是什么 ==============="
ps -o pid,ppid,pgid,sid,tty,stat,lstart,args -p 94237 2>&1
echo
echo "cmdline: $(tr '\0' ' ' < /proc/94237/cmdline 2>/dev/null)"
echo "cwd:     $(readlink /proc/94237/cwd 2>/dev/null)"
echo "stdin:   $(readlink /proc/94237/fd/0 2>/dev/null)"
echo "stdout:  $(readlink /proc/94237/fd/1 2>/dev/null)"
echo "stderr:  $(readlink /proc/94237/fd/2 2>/dev/null)"
echo
echo "→ 若 stdout/stderr 指向日志文件、stdin=/dev/null、tty=?，则该会话与 SSH 完全无关。"

echo
echo "=============== 2) 是否属于任何 sshd 会话 ==============="
echo "94237 的祖先链："
P=94237
for i in 1 2 3 4 5 6; do
    [ -d "/proc/$P" ] || break
    PP=$(awk '{print $4}' /proc/$P/stat 2>/dev/null)
    C=$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null | cut -c1-90)
    echo "  pid=$P ppid=$PP  cmd=$C"
    [ "$P" = "1" ] && break
    [ -z "$PP" ] && break
    [ "$PP" = "0" ] && break
    P=$PP
done

echo
echo "=============== 3) 整个 v2main 矩阵进程组 ==============="
pgrep -f "run_experiment_matrix.py" 2>&1 | head -3
ps -eo pid,ppid,pgid,sid,tty,etime,cmd 2>/dev/null | grep -E "run_experiment_matrix|train_full\.py" | grep -v grep | head -6

echo
echo "=============== 4) 训练日志活跃度（判断真在跑）==============="
ML=$(readlink /proc/491229/fd/1 2>/dev/null)
echo "训练日志: $ML"
echo "文件大小: $(stat -c %s "$ML" 2>/dev/null) bytes"
echo "末次修改: $(stat -c %y "$ML" 2>/dev/null)"
echo "--- 日志尾部 8 行 ---"
tail -8 "$ML" 2>&1

echo
echo "=============== 5) 30s 内日志是否增长（决定性活跃证据）==============="
S1=$(stat -c %s "$ML" 2>/dev/null || echo 0)
sleep 30
S2=$(stat -c %s "$ML" 2>/dev/null || echo 0)
echo "30s 内: $S1 -> $S2 bytes（增长 $((S2-S1))）"
echo "GPU util: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1)"
echo "训练主进程状态: $(ps -o stat= -p 491229 2>/dev/null)  (R/S 正常，Z 僵尸)"

echo
echo "=============== 6) SIGHUP 处置（nohup 是否生效）==============="
echo "训练主进程 SIGHUP 掩码/处置："
grep -E "SigIgn|SigCgt" /proc/491229/status 2>/dev/null
/opt/conda/bin/python - <<'PY'
# SIGHUP=1；bit0 置位表示被忽略
try:
    st = open("/proc/491229/status").read()
    def mask(name):
        for ln in st.splitlines():
            if ln.startswith(name):
                return int(ln.split()[1], 16)
        return 0
    ign, cgt = mask("SigIgn"), mask("SigCgt")
    print(f"SigIgn=0x{ign:x}  SigCgt=0x{cgt:x}")
    print(f"SIGHUP(1) 被忽略: {bool(ign & 1)}   被捕获: {bool(cgt & 1)}")
    print("→ 终端挂断信号 SIGJUP 不会杀死它" if (ign & 1) or (cgt & 1) else "→ 注意：SIGHUP 未忽略/未捕获")
except Exception as e:
    print("读取失败:", e)
PY

echo
echo "=============== 7) 断网后训练是否需要网络 ==============="
echo "训练依赖远端数据源检查（不应有网络 IO）："
ss -tnp 2>/dev/null | grep -E "491229|94237" | head -5 || echo "训练进程无任何 TCP 连接（纯本地计算）"
echo "数据集本地位臒: /root/rivermind-data/uav_data_v2/  $(ls /root/rivermind-data/uav_data_v2 2>/dev/null | head -3 | tr '\n' ' ')"
