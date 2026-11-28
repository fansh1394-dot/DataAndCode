#!/bin/bash
# 执行「可安全丢弃」清单（第六部分 6.1）—— 仅删除高置信度的冒烟/调试/旧可视化
set +e
RT=/root/rivermind-data/MutilModel_3485988898/ResTest
cd "$RT" || exit 1

echo "清理前总占用: $(du -sh . | cut -f1)"
echo

DISCARD=(
  "_smoke_v2_N0_s0"
  "_smoke_v2_S3_s0"
  "_stopped_v2_N0_s0_ep3"
  "_b32_v2_N0_s0"
  "_oom_v2_N0_s0_b48"
  "_oom_v2_N0_s0_b64"
  "Untitled Folder"
  "predict_img_dual"
  "predict_video_dual"
  "predict_video_dual_fixed"
  "predict_video_dual_fixed_aff"
)

for d in "${DISCARD[@]}"; do
  if [ -e "$d" ]; then
    sz=$(du -sh "$d" 2>/dev/null | cut -f1)
    rm -rf "$d"
    echo "  已删除: $d ($sz)"
  else
    echo "  跳过(不存在): $d"
  fi
done

echo
echo "清理后总占用: $(du -sh . | cut -f1)"
echo
echo "保留的实验目录:"
ls -d */ | grep -vE '^predict_' | sed 's/^/  /'
echo
echo "保留的可视化目录:"
ls -d predict_*/ 2>/dev/null | sed 's/^/  /'
