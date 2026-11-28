#!/bin/bash
RT=/root/rivermind-data/MutilModel_3485988898/ResTest
cd "$RT" || exit 1
echo "=== 各目录 weights 明细 ==="
for d in */; do
  d=${d%/}
  if [ -d "$d/weights" ]; then
    n=$(ls "$d/weights"/*.pt 2>/dev/null | wc -l)
    sz=$(du -sh "$d/weights" 2>/dev/null | cut -f1)
    printf '%-28s %3s 个 .pt  %s\n' "$d" "$n" "$sz"
  fi
done
echo
echo "=== 训练进程 ==="
pgrep -af 'train_full' | head -3
echo
echo "=== S8a_fix 进度 ==="
if [ -f v2_S8a_fix_s0/results.csv ]; then
  echo "完成轮数: $(($(wc -l < v2_S8a_fix_s0/results.csv) - 1))"
else
  echo "results.csv 未生成"
fi
echo
echo "=== ResTest 总占用 ==="
du -sh "$RT"
