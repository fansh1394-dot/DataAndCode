#!/bin/bash
# 守护武装后巡检：pidfile、进程树、日志首行、训练/GPU 现状。
set -u
L=/root/rivermind-data/logs
RUN=/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0
PIDF=$L/.watch_S3.pid

echo "=============== 守护状态 ==============="
if [ -f "$PIDF" ]; then
    P=$(cat "$PIDF")
    echo "pidfile = $PIDF  ->  pid=$P"
    if kill -0 "$P" 2>/dev/null; then
        echo "状态 = 存活"
        ps -o pid,ppid,etime,stat,args -p "$P" 2>&1 | tail -2
    else
        echo "状态 = 已退出（pid 不存在）"
    fi
else
    echo "pidfile 不存在 -> 守护未在运行"
fi

echo
echo "=============== 守护全部相关进程 ==============="
pgrep -fa "watch_s3_final_eval.sh" 2>&1 | head -5
echo "-- eval 相关 --"
pgrep -fc "eval_hard_subset.py" 2>/dev/null || echo 0

echo
echo "=============== 实时日志（首 25 行）==============="
head -25 "$L/watch_S3.log" 2>&1
echo "..."
echo "--- 尾部 ---"
tail -5 "$L/watch_S3.log" 2>&1
echo "行数 = $(wc -l < "$L/watch_S3.log" 2>/dev/null || echo 0)"

echo
echo "=============== boot log ==============="
cat "$L/watch_S3_boot.log" 2>&1 | head -10

echo
echo "=============== 目标现状 ==============="
echo "S3 轮数 = $(( $(wc -l < "$RUN/results.csv" 2>/dev/null || echo 1) - 1 ))/100"
echo -n "best.pt: "; stat -c 'size=%s mtime=%y' "$RUN/weights/best.pt" 2>&1
echo "训练进程数 = $(pgrep -fc 'train_full.py.*--name v2_S3_s0' 2>/dev/null || echo 0)"
echo "磁盘: $(df -h /root/rivermind-data | tail -1)"

echo
echo "=============== 套件清单（交付物）==============="
S=/root/rivermind-data/scripts
for f in compare_hard_final.sh watch_s3_final_eval.sh launch_watch_eval.sh eval_hard.sh eval_hard_subset.py; do
    printf '%-28s %8s bytes  md5=%s\n' "$f" "$(wc -c < "$S/$f")" "$(md5sum "$S/$f" | cut -d' ' -f1)"
done
