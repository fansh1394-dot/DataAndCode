#!/bin/bash
# ResTest 全目录审计：为「可丢弃结果」清单收集证据
RT=/root/rivermind-data/MutilModel_3485988898/ResTest
cd "$RT" || exit 1

echo "===== 各实验目录审计 ====="
printf '%-40s %-8s %-10s %-8s %-8s %s\n' DIR SIZE ROWS FINAL BEST CREATED
for d in */; do
  d=${d%/}
  sz=$(du -sh "$d" 2>/dev/null | cut -f1)
  rows=$(wc -l < "$d/results.csv" 2>/dev/null || echo 0)
  fv=$([ -f "$d/final_validation.json" ] && echo Y || echo N)
  bp=$([ -f "$d/weights/best.pt" ] && echo Y || echo N)
  ct=$(stat -c '%y' "$d" 2>/dev/null | cut -d' ' -f1)
  printf '%-40s %-8s %-10s %-8s %-8s %s\n' "$d" "$sz" "$rows" "$fv" "$bp" "$ct"
done

echo
echo "===== ResTest 总占用 ====="
du -sh "$RT"
echo
echo "===== 根目录实验结果文件 ====="
ls -la /root/rivermind-data/MutilModel_3485988898/ResTest/*.pt /root/rivermind-data/MutilModel_3485988898/ResTest/*.json 2>/dev/null
echo
echo "===== 预测输出目录（可视化，非实验）====="
du -sh /root/rivermind-data/MutilModel_3485988898/ResTest/predict_* 2>/dev/null
