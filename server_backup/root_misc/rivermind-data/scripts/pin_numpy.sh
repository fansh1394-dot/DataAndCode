#!/bin/bash
set +e
PY=/opt/conda/envs/rivermind/bin/python
echo "--- 回退 numpy 到 <2.0（项目要求），并保持 albumentations ---"
$PY -m pip install 'numpy>=1.24,<2.0' 'opencv-python>=4.7,<5' 2>&1 | tail -8
echo
echo "--- 复核版本 ---"
$PY - <<'PYEOF'
import numpy, cv2, albumentations
print("numpy        ", numpy.__version__)
print("cv2          ", cv2.__version__)
print("albumentations", albumentations.__version__)
PYEOF
echo
echo "--- 关键回归：ultralytics + torch 仍可用 ---"
cd /3250410011/root/rivermind-data/MutilModel_3485988898
$PY -c "import ultralytics, torch, numpy; print('ultralytics', ultralytics.__version__); print('numpy', numpy.__version__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | grep -vE "FutureWarning|warnings.warn|def forward|def backward" | tail -8
