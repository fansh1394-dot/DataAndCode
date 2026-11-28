#!/bin/bash
# 把监控/诊断脚本从临时的 /root 迁移到持久 GPFS 路径
set +e
DST=/3250410011/root/rivermind-data/tools
mkdir -p "$DST"

# 需要持久化的脚本（监控 / 诊断 / 训练启动 / 环境）
FILES=(
  monitor.sh
  verify_code_sync.sh
  gpu_mem_compare.py
  s8a_compare_cols.py
  s8a_fix_progress.py
  s8a_loss_scale_check.py
  s8a_same_epoch.py
  summarize_all_runs.py
  rerun_s9_pseudofusion_fix.sh
  post_restart_prep.sh
  clean_epoch_weights.sh
  verify_after_upload.sh
  setup_env.sh
)

echo "=== 复制到持久路径 $DST ==="
for f in "${FILES[@]}"; do
  if [ -f "/root/$f" ]; then
    cp -f "/root/$f" "$DST/$f"
    echo "  ✓ $f"
  else
    echo "  – $f (源不存在，跳过)"
  fi
done

echo
echo "=== 持久路径内容 ==="
ls -la "$DST"

echo
echo "=== 建一个便捷软链 /root/monitor.sh -> 持久版（本会话可用）==="
# 若 /root/monitor.sh 存在则替换为指向持久版的软链，避免版本分叉
if [ -e "$DST/monitor.sh" ]; then
  ln -sfn "$DST/monitor.sh" /root/monitor.sh
  echo "  /root/monitor.sh -> $DST/monitor.sh"
fi
ln -sfn "$DST" /root/rivermind-tools
echo "  /root/rivermind-tools -> $DST"
