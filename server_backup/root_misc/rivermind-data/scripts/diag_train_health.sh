#!/bin/bash
# 深度确认 S3 训练是否仍在推进（此前 `pgrep -af "train.py|yolo"` 返回空，与 GPU 占用矛盾）。
# 只读诊断，不触碰训练目录内容。
set -u
ROOT=/root/rivermind-data
RES="${ROOT}/MutilModel_3485988898/ResTest"

echo "===== A) 全量 python 进程（看谁占着显存） ====="
ps -eo pid,ppid,etime,pcpu,rss,args | grep -E "python|train" | grep -v grep

echo
echo "===== B) 各种 pgrep 口径 ====="
echo "pgrep -fc train.py            : $(pgrep -fc 'train.py' 2>/dev/null || echo 0)"
echo "pgrep -fc matrix              : $(pgrep -fc 'matrix' 2>/dev/null || echo 0)"
echo "pgrep -fc yolov8/ultralytics  : $(pgrep -fc 'ultralytics' 2>/dev/null || echo 0)"
echo "pgrep -fc python              : $(pgrep -fc 'python' 2>/dev/null || echo 0)"

echo
echo "===== C) GPU 上跑的是什么 ====="
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv 2>/dev/null

echo
echo "===== D) 文件推进证据（等 60s 看 mtime / 行数是否变化） ====="
f_S3="${RES}/v2_S3_s0/results.csv"
f_log=$(ls -t "${ROOT}/logs"/matrix_v2main_*.log 2>/dev/null | head -1)
echo "results.csv : $(stat -c '%y  size=%s' "$f_S3" 2>/dev/null)"
echo "log         : ${f_log}"
echo "log mtime   : $(stat -c '%y  size=%s' "$f_log" 2>/dev/null)"
n1=$(wc -l < "$f_S3" 2>/dev/null)
s1=$(stat -c %s "$f_log" 2>/dev/null)
echo "T0: rows=${n1} logsize=${s1}"
sleep 60
n2=$(wc -l < "$f_S3" 2>/dev/null)
s2=$(stat -c %s "$f_log" 2>/dev/null)
echo "T+60: rows=${n2} logsize=${s2}"
if [ "$n1" != "$n2" ] || [ "$s1" != "$s2" ]; then
    echo "ALIVE: 有推进 (rows ${n1}->${n2}, log ${s1}->${s2})"
else
    echo "STALLED: 60s 内无变化，需警惕"
fi

echo
echo "===== E) 训练日志尾部（把 \\r 进度条拆行后抓关键行） ====="
tr '\r' '\n' < "$f_log" 2>/dev/null | grep -aE "^\s+[0-9]+/100|Epoch|GPU_mem|all |early stop|Traceback|CUDA out of memory|launching" | tail -25

echo
echo "===== F) 错误扫描（排除 error_report_multi 假阳性） ====="
tr '\r' '\n' < "$f_log" 2>/dev/null | grep -aiE "traceback|cuda out of memory|RuntimeError|assert" | tail -10
echo "(以上为空即无错误)"
