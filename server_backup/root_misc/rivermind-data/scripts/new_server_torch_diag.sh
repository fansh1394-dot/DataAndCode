#!/bin/bash
set +e
echo "===== A) torch 导入单独计时（30s 超时）====="
timeout 30 /opt/conda/bin/python -c "import torch; print('torch ok', torch.__version__)" 2>&1
echo "torch-only exit=$?"
echo
echo "===== B) 纯 numpy 导入（确认解释器本身正常）====="
timeout 30 /opt/conda/bin/python -c "import numpy; print('numpy ok', numpy.__version__)" 2>&1
echo "numpy exit=$?"
echo
echo "===== C) torch 是否因 CUDA 初始化卡住（禁 CUDA 试）====="
timeout 40 env CUDA_VISIBLE_DEVICES="" /opt/conda/bin/python -c "import torch; print('torch cpu-only ok', torch.__version__, torch.cuda.is_available())" 2>&1
echo "torch-cpu exit=$?"
echo
echo "===== D) cv2 / ultralytics 探测 ====="
timeout 30 /opt/conda/bin/python -c "import cv2; print('cv2', cv2.__version__)" 2>&1 | tail -3
timeout 30 /opt/conda/bin/python -c "import ultralytics; print('ultralytics', ultralytics.__version__)" 2>&1 | tail -3
echo
echo "===== E) 项目自带依赖清单 ====="
D=/3250410011/root/rivermind-data/MutilModel_3485988898
echo "--- requirements.txt ---"
cat "$D/requirements.txt" 2>/dev/null || echo "no requirements.txt at project root"
ls -la "$D"/*.txt "$D"/tools/*.py 2>/dev/null
echo "--- check_min_env.py 内容（头 60 行）---"
head -60 "$D/tools/check_min_env.py" 2>/dev/null || echo "no check_min_env.py"
echo
echo "===== F) 是否存在项目 venv ====="
ls -d "$D"/venv "$D"/.venv /3250410011/root/*venv* 2>/dev/null || echo "no venv found"
echo
echo "===== G) ultralytics 包是否来源项目目录 ====="
ls -la "$D/ultralytics/__init__.py" 2>/dev/null
grep -m1 "__version__" "$D/ultralytics/__init__.py" 2>/dev/null
