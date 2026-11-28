#!/bin/bash
# 核验本地代码是否包含全部改动（上传前自检）
set +e
R=/3250410011/root/rivermind-data/MutilModel_3485988898
echo "本地上传前核验（服务器 $R）"
echo "--- 用 grep -c 确认每条改动都在 ---"
for pair in \
  "train_full.py:--mm-gate-reg-weight" \
  "train_full.py:--mm-fuse-ir-label-on-mask" \
  "train_full.py:--amp" \
  "ultralytics/cfg/default.yaml:mm_gate_reg_weight" \
  "ultralytics/cfg/default.yaml:mm_fuse_ir_label_on_mask" \
  "ultralytics/nn/mm/dual_loss.py:_gate_activation_reg" \
  "ultralytics/nn/mm/dual_loss.py:_resolve_fuse_label_keys" \
  "ultralytics/nn/mm/dual_loss.py:last_raw_branch_loss" \
  "ultralytics/nn/tasks.py:_mm_fusion_drop_per_sample" \
  "ultralytics/nn/mm/dual_val.py:_composite_stats" \
  "ultralytics/nn/mm/gated_fusion.py:_gate_raw" \
; do
  f="${pair%%:*}"; pat="${pair##*:}"
  n=$(grep -c "$pat" "$R/$f" 2>/dev/null)
  flag=$([ "$n" -gt 0 ] && echo OK || echo MISSING)
  printf '  [%s] %-45s %s\n' "$flag" "$f :: $pat" "$n"
done
