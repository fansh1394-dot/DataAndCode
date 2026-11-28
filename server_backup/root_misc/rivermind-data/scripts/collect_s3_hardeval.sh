#!/bin/bash
# 等待 S3 困难子集评测收尾，收集结果；同时确认训练进程仍存活（此前训练显存从 21646MiB 掉到 6706MiB）。
set -u
ROOT=/root/rivermind-data
RES="${ROOT}/MutilModel_3485988898/ResTest"

echo "===== 1) 等评测结束（最多 300s） ====="
for i in $(seq 1 30); do
    if ! pgrep -f "eval_hard_subset.py" >/dev/null 2>&1; then
        echo "评测进程已退出（第 ${i} 次轮询，约 $((i*10))s）"
        break
    fi
    sleep 10
done
if pgrep -f "eval_hard_subset.py" >/dev/null 2>&1; then
    echo "仍在运行，继续等 120s"
    sleep 120
fi

LOG=$(ls -t "${ROOT}/logs"/eval_hard_S3mid_*.log 2>/dev/null | head -1)
echo "LOG=${LOG}"
echo
echo "===== 2) 评测完整输出 ====="
tr '\r' '\n' < "$LOG" 2>/dev/null | grep -avE "已处理 [0-9]+ 批"

echo
echo "===== 3) 结果 JSON ====="
cat "${ROOT}/logs/hard_eval_S3mid.json" 2>/dev/null || echo "尚无 JSON"

echo
echo "===== 4) 训练进程健康（关键：确认没被评测挤死） ====="
echo "rank0 pid 491229 alive: $(kill -0 491229 2>/dev/null && echo YES || echo NO)"
pgrep -fc "train_full.py" | sed 's/^/train_full.py 进程数: /'
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo "--- 训练日志是否仍在推进（等 45s） ---"
f_log=$(ls -t "${ROOT}/logs"/matrix_v2main_*.log 2>/dev/null | head -1)
s1=$(stat -c %s "$f_log"); sleep 45; s2=$(stat -c %s "$f_log")
echo "logsize ${s1} -> ${s2}  $([ "$s1" != "$s2" ] && echo ALIVE || echo STALLED)"
echo "--- 训练进度尾部 ---"
tr '\r' '\n' < "$f_log" 2>/dev/null | grep -aE "^\s+[0-9]+/100" | tail -3
echo "--- 训练错误扫描 ---"
tr '\r' '\n' < "$f_log" 2>/dev/null | grep -aiE "traceback|cuda out of memory|RuntimeError" | tail -5
echo "(以上为空即无错误)"
