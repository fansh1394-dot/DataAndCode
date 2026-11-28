#!/usr/bin/env bash
# 探针：确认新端口(30932)这台机器上项目/数据/权重是否就位
echo "=== 0) 基本环境 ==="
date '+%F %T'
hostname
uname -r
echo

echo "=== 1) rivermind-data 根目录 ==="
ls -la /root/rivermind-data/ 2>&1 | head -40
echo

echo "=== 2) 项目目录 ==="
PROJ=/root/rivermind-data/MutilModel_3485988898
if [ -d "$PROJ" ]; then
  echo "OK 项目存在: $PROJ"
  ls -la "$PROJ" 2>&1 | head -40
else
  echo "MISS 项目不存在: $PROJ"
fi
echo

echo "=== 3) 训练结果目录 ResTest ==="
ls -la "$PROJ/ResTest/" 2>&1 | head -20
echo

echo "=== 4) N0/S3 权重 ==="
for t in v2_N0_s0 v2_S3_s0; do
  echo "--- $t ---"
  ls -l --time-style=+%F_%T "$PROJ/ResTest/$t/weights/" 2>&1 | tail -8
  echo "results.csv 行数: $(wc -l < "$PROJ/ResTest/$t/results.csv" 2>/dev/null || echo NA)"
done
echo

echo "=== 5) 数据集 v2 ==="
ls -la /root/rivermind-data/uav_data_v2/ 2>&1 | head -20
echo

echo "=== 6) scripts 目录 ==="
ls -la /root/rivermind-data/scripts/ 2>&1 | tail -20
echo

echo "=== 7) GPU ==="
nvidia-smi 2>&1 | head -20
echo

echo "=== 8) 磁盘 ==="
df -h /root/rivermind-data 2>&1
echo

echo "=== 9) python ==="
/opt/conda/bin/python -c "import torch,ultralytics;print('torch',torch.__version__,'ultralytics',ultralytics.__version__)" 2>&1
echo

echo "=== 10) 训练进程 ==="
pgrep -af 'train_full.py|train_dual|yolo' 2>&1 | head