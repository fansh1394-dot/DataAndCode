#!/usr/bin/env bash
PROJ=/root/rivermind-data/MutilModel_3485988898
echo "=== A) 本地 ultralytics 目录 ==="
ls -la "$PROJ/ultralytics/" 2>&1 | head -30
echo "版本: $(grep -m1 __version__ "$PROJ/ultralytics/__init__.py" 2>&1)"
echo

echo "=== B) train_full.py 里 mask/dfs/config 相关参数 ==="
grep -n -E "mm-fusion-rgb-mask|mm_dfs_weight|mm-dfs-weight|fusion_rgb_mask|dual-fusion-reliable|epoch.start|mask_fill|mask-fill" "$PROJ/train_full.py" 2>&1 | head -60
echo

echo "=== C) train_full.py argparse 全量（找 mask/dfs 开关） ==="
grep -n "add_argument" "$PROJ/train_full.py" 2>&1 | grep -i -E "mask|dfs|fuse|modal|drop|dual" | head -40
echo

echo "=== D) 谁定义了 v2_N0_s0 / v2_S3_s0 / dual-fusion-reliable ==="
grep -rn -l -E "v2_S3_s0|dual-fusion-reliable|dual-fusion-reliable" "$PROJ" /root/rivermind-data/scripts 2>/dev/null | head -20
echo "--- 具体行 ---"
grep -rn -E "v2_S3_s0|dual-fusion-reliable" "$PROJ" /root/rivermind-data/scripts 2>/dev/null | grep -v "\.log\|\.csv\|Binary" | head -30
echo

echo "=== E) 矩阵定义文件 ==="
ls -la "$PROJ/scripts/" 2>&1 | head -30
echo "--- run_experiment_matrix.py 存在? ---"
ls -l "$PROJ/scripts/run_experiment_matrix.py" /root/rivermind-data/scripts/run_experiment_matrix.py 2>&1
echo

echo "=== F) ResTest/v2_S3_s0 目录内容 ==="
ls -la "$PROJ/ResTest/v2_S3_s0/" 2>&1
echo "--- args.yaml (S3) ---"
cat "$PROJ/ResTest/v2_S3_s0/args.yaml" 2>&1 | head -80
echo

echo "=== G) args.yaml (N0) ==="
cat "$PROJ/ResTest/v2_N0_s0/args.yaml" 2>&1 | head -80