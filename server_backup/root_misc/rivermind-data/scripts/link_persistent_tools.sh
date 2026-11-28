#!/bin/bash
# 建立 /root 便捷软链 -> 持久 tools 目录，并核验全套脚本
set +e
DST=/3250410011/root/rivermind-data/tools
RT=/3250410011/root/rivermind-data/MutilModel_3485988898/ResTest

echo "=== 1) 持久 tools 目录完整清单 ==="
ls -la "$DST"

echo
echo "=== 2) 建立 /root 便捷软链（本容器内可用；重建后需重跑本脚本）==="
for f in "$DST"/*; do
  b=$(basename "$f")
  ln -sfn "$f" "/root/$b"
done
ln -sfn "$DST" /root/rivermind-tools
echo "  已为 $(ls "$DST" | wc -l) 个脚本建立 /root 软链"
echo "  /root/monitor.sh -> $(readlink /root/monitor.sh)"

echo
echo "=== 3) 核验关键脚本可运行 ==="
echo -n "  monitor.sh 语法: "; bash -n "$DST/monitor.sh" && echo OK
echo -n "  verify_code_sync.sh 语法: "; bash -n "$DST/verify_code_sync.sh" && echo OK

echo
echo "=== 4) 训练状态 ==="
echo "  进程数: $(pgrep -f 'train_full.py' | wc -l)"
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader | sed 's/^/  /'
if [ -f "$RT/v2_S9_fix_s0/results.csv" ]; then
  echo "  S9_fix 完成轮数: $(($(wc -l < "$RT/v2_S9_fix_s0/results.csv") - 1))"
fi

echo
echo "=== 5) 持久化验证结论 ==="
echo "  持久路径: $DST   （GPFS，容器重建不丢）"
echo "  临时路径: /root/xxx → 软链到持久版（重建后失效，重跑本脚本即可恢复）"
