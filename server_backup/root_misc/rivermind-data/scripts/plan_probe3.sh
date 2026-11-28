#!/bin/bash
# 查清 mm_dfs_weight / mm_fusion_rgb_mask_p 的确切语义与默认值
set -u
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }
REPO=/root/rivermind-data/MutilModel_3485988898

SEP
echo "A. 两个参数的定义位置与默认值"
SEP
echo "--- A1. mm_dfs_weight ---"
grep -rn "mm_dfs_weight" "$REPO" --include=*.py 2>/dev/null | head -20
echo
echo "--- A2. mm_fusion_rgb_mask_p ---"
grep -rn "mm_fusion_rgb_mask_p" "$REPO" --include=*.py 2>/dev/null | head -20

SEP
echo "B. rgb_mask 实现（随机遮蔽 RGB 通道？）"
SEP
grep -rn "rgb_mask" "$REPO/ultralytics" --include=*.py 2>/dev/null | head -30

SEP
echo "C. dfs 实现（dfs_weight / _dfs）"
SEP
grep -rn "dfs_weight\|def _dfs\|dfs_val\|class .*DFS" "$REPO/ultralytics" --include=*.py 2>/dev/null | head -30

SEP
echo "D. 训练时这两个参数的生效代码上下文"
SEP
DL=$REPO/ultralytics/nn/mm/dual_loss.py
echo "--- D1. rgb_mask 应用处（含上下文 20 行） ---"
L=$(grep -n "rgb_mask" "$DL" 2>/dev/null | head -1 | cut -d: -f1)
if [ -n "$L" ]; then
  ST=$((L-25)); [ $ST -lt 1 ] && ST=1
  sed -n "${ST},$((L+25))p" "$DL"
else
  echo "  dual_loss.py 内无 rgb_mask，改在 trainer 里？"
  grep -rn "rgb_mask" "$REPO/ultralytics/engine" --include=*.py 2>/dev/null | head -20
fi

SEP
echo "E. S3 与 N0 args 中所有 mm_* 字段"
SEP
for d in v2_N0_s0 v2_S3_s0; do
  echo "--- $d ---"
  grep -E "^mm_" "$REPO/ResTest/$d/args.yaml" 2>/dev/null | nl
done

echo
echo "REMOTE_DONE"
