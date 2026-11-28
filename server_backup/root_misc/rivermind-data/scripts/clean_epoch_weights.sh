#!/bin/bash
# 清理各实验的中间 epoch*.pt，仅保留 best.pt / last.pt
# 断言：绝不删除 v2_S8a_fix_s0（正在训练）
set +e
RT=/root/rivermind-data/MutilModel_3485988898/ResTest
cd "$RT" || exit 1

echo "清理前 ResTest 占用: $(du -sh . | cut -f1)"
echo
total_freed=0
for d in */; do
  d=${d%/}
  [ -d "$d/weights" ] || continue
  # 保护正在训练的目录
  if [ "$d" = "v2_S8a_fix_s0" ]; then
    echo "  跳过(训练中): $d"
    continue
  fi
  before=$(du -sm "$d/weights" 2>/dev/null | cut -f1)
  n_before=$(ls "$d/weights"/epoch*.pt 2>/dev/null | wc -l)
  # 仅删中间 epoch 权重，保留 best.pt / last.pt
  rm -f "$d/weights"/epoch*.pt
  after=$(du -sm "$d/weights" 2>/dev/null | cut -f1)
  freed=$((before - after))
  total_freed=$((total_freed + freed))
  printf '  %-28s 删除 %2s 个 epoch*.pt, 释放 %4s MB\n' "$d" "$n_before" "$freed"
done

echo
echo "清理后 ResTest 占用: $(du -sh . | cut -f1)"
echo "本次共释放: ${total_freed} MB"
echo
echo "剩余权重文件核对："
for d in */; do
  d=${d%/}
  [ -d "$d/weights" ] || continue
  printf '  %-28s %s\n' "$d" "$(ls "$d/weights" | tr '\n' ' ')"
done
