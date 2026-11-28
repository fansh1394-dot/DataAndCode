#!/bin/bash
# 重启后：清理旧 S9_fix（batch16 残缺），为 A2（batch32 fp32）做干净启动
set +e
RT=/root/rivermind-data/MutilModel_3485988898/ResTest

echo "=== 1) 真实训练进程核查（用 pgrep -f，排除自身）==="
n=$(pgrep -f 'train_full.py' | wc -l)
echo "train_full.py 进程数: $n"
if [ "$n" -gt 0 ]; then
  echo "存在训练进程，先停止："
  pkill -9 -f 'train_full.py'
  sleep 6
  echo "停止后剩余: $(pgrep -f 'train_full.py' | wc -l)"
fi

echo
echo "=== 2) 清理 batch16 残缺目录 ==="
if [ -d "$RT/v2_S9_fix_s0" ]; then
  rm -rf "$RT/v2_S9_fix_s0"
  echo "已删除 $RT/v2_S9_fix_s0"
else
  echo "无残留"
fi

echo
echo "=== 3) GPU 现状（应几乎全空）==="
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

echo
echo "=== 4) 代码同步复核（重启后再确认一次）==="
R=/3250410011/root/rivermind-data/MutilModel_3485988898
for pair in \
  "train_full.py:--mm-fuse-ir-label-on-mask" \
  "train_full.py:--amp" \
  "ultralytics/nn/mm/dual_loss.py:_resolve_fuse_label_keys" \
  "ultralytics/nn/tasks.py:_mm_fusion_drop_per_sample" \
  "ultralytics/cfg/default.yaml:mm_fuse_ir_label_on_mask" \
; do
  f="${pair%%:*}"; pat="${pair##*:}"
  n2=$(grep -c "$pat" "$R/$f" 2>/dev/null)
  printf '  [%s] %s :: %s (%s)\n' "$([ "$n2" -gt 0 ] && echo OK || echo MISS)" "$f" "$pat" "$n2"
done
