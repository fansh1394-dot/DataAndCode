#!/bin/bash
# 保存镜像前的环境清理与体检
set +e
echo "===== 1) 定位残留 python 进程 ====="
ps -o pid,etime,pcpu,pmem,cmd -p 794 2>/dev/null
echo "--- 该进程的父子链 ---"
ps -o pid,ppid,cmd --ppid 794 2>/dev/null
echo "--- 其父进程 ---"
PPID794=$(ps -o ppid= -p 794 2>/dev/null | tr -d ' ')
echo "ppid=$PPID794"; ps -o pid,cmd -p "$PPID794" 2>/dev/null

echo
echo "===== 2) 清理：杀掉无主的探索进程（非 jupyter / 非训练）====="
# 仅杀父进程已消失的孤儿 python（防止误杀 jupyter 或真实训练）
if [ -n "$PPID794" ] && ! ps -p "$PPID794" >/dev/null 2>&1; then
  echo "PID 794 为孤儿进程，kill -9"
  kill -9 794 2>/dev/null
else
  echo "PID 794 仍有父进程，跳过（请人工确认）"
fi

echo
echo "===== 3) 清理后进程快照 ====="
ps aux | grep -E 'python' | grep -v grep

echo
echo "===== 4) GPU 占用（应为 0）====="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
