#!/bin/bash
# 1) 追查 3 个困难帧的来源与标签；2) 报告 S3 当前进度与运行节奏。
set -u
H=/root/rivermind-data/uav_hard_test
S=/root/rivermind-data/scripts

echo "===== 3 帧在困难集内的文件与标签 ====="
for s in 20190925_111757_1_9_00780 20190926_102042_1_2_00825 20190925_111757_1_9_00785; do
  printf "  %s\n" "$s"
  for d in images/test images_ir/test labels/test labels_ir/test; do
    f="$H/$d/$s"; ok=N; sz=0
    for ext in jpg txt; do
      if [ -f "$f.$ext" ]; then ok=Y; sz=$(stat -c %s "$f.$ext"); break; fi
    done
    printf "     %-16s 存在=%-2s 大小=%s\n" "$d" "$ok" "$sz"
  done
done

echo
echo "===== 全盘搜索这 3 个 stem 的出处 ====="
for s in 20190925_111757_1_9_00780 20190926_102042_1_2_00825; do
  n=$(find /root/rivermind-data -name "${s}.*" 2>/dev/null | wc -l)
  echo "  $s 全盘命中 $n 个文件"
  find /root/rivermind-data -name "${s}.*" 2>/dev/null | head -4 | sed 's/^/     /'
done

echo
echo "===== 困难子集构造报告关键字段 ====="
/opt/conda/bin/python - <<'PY'
import json, os
H="/root/rivermind-data/uav_hard_test"
p=f"{H}/hard_subset_report.json"
if os.path.exists(p):
    d=json.load(open(p,encoding="utf-8"))
    if isinstance(d,dict):
        for k,v in d.items():
            s=str(v)
            print(f"  {k} = {s[:200]}{'...' if len(s)>200 else ''}")
else:
    print("  报告缺失")
# 统计困难集四个目录文件数
for d in ("images/test","images_ir/test","labels/test","labels_ir/test"):
    n=len(os.listdir(f"{H}/{d}"))
    print(f"  {d} 文件数={n}")
PY

echo
echo "===== S3 训练进度与节奏 ====="
RES=/root/rivermind-data/MutilModel_3485988898/ResTest
f=$RES/v2_S3_s0/results.csv
echo "  results.csv 行数=$(( $(wc -l < "$f") - 1 ))"
echo "  results.csv mtime=$(stat -c %y "$f")"
sleep 30
echo "  30秒后 mtime=$(stat -c %y "$f")  行数=$(( $(wc -l < "$f") - 1 ))"
echo "  rank0 alive: $(kill -0 491229 2>/dev/null && echo YES || echo NO)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | head -3
echo "  --- 最新 results.csv 行 ---"
tail -2 "$f"
