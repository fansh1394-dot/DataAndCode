#!/usr/bin/env bash
# 定位可用的 python 解释器与 ultralytics 安装位置
echo "=== A) PATH 中的 python ==="
which -a python python3 2>&1
echo "python3: $(python3 -V 2>&1)"
echo

echo "=== B) conda envs ==="
ls -la /opt/conda/envs/ 2>&1
/opt/conda/bin/conda env list 2>&1 | head -20
echo

echo "=== C) 逐个解释器测 ultralytics/torch ==="
for P in /opt/conda/bin/python /usr/bin/python3 /usr/local/bin/python3 /opt/conda/envs/*/bin/python; do
  [ -x "$P" ] || continue
  V=$("$P" -V 2>&1)
  U=$("$P" -c "import ultralytics;print(ultralytics.__version__)" 2>&1 | tail -1)
  T=$("$P" -c "import torch;print(torch.__version__, torch.cuda.is_available())" 2>&1 | tail -1)
  echo "[$P] $V | ultralytics=$U | torch=$T"
done
echo

echo "=== D) 全盘搜 ultralytics 包目录 ==="
find / -maxdepth 8 -type d -name ultralytics -not -path '*/node_modules/*' 2>/dev/null | head -20
echo

echo "=== E) site-packages 里找 ultralytics ==="
find / -maxdepth 7 -type d -name "ultralytics*" 2>/dev/null | grep -i site-packages | head -20
echo

echo "=== F) pip 列表（conda base）==="
/opt/conda/bin/pip list 2>/dev/null | grep -i -E "ultralytics|torch|opencv|numpy" | head
echo

echo "=== G) 启动脚本内容 ==="
echo "--- /root/rivermind-data/run_train.sh ---"
cat /root/rivermind-data/run_train.sh 2>&1
echo
echo "--- scripts/launch_matrix.sh ---"
cat /root/rivermind-data/scripts/launch_matrix.sh 2>&1
echo

echo "=== H) 历史命令线索 ==="
grep -h -o -E "/[a-zA-Z0-9_./-]*python[0-9.]*" /root/.bash_history 2>/dev/null | sort | uniq -c | sort -rn | head -10
echo
echo "--- bash_history 里 ultralytics/train_full 相关 ---"
grep -h -E "train_full|ultralytics" /root/.bash_history 2>/dev/null | tail -15