#!/bin/bash
set +e
PY=/opt/conda/envs/rivermind/bin/python
echo "--- 卸载 opencv-python-headless 5.x（会强制 numpy>=2，与项目要求冲突）---"
$PY -m pip uninstall -y opencv-python-headless opencv-python 2>&1 | tail -3
echo "--- 安装 opencv-python 4.x（兼容 numpy<2）---"
$PY -m pip install 'opencv-python>=4.7,<4.12' 'numpy>=1.24,<2.0' 2>&1 | tail -6
echo
echo "--- 最终版本复核 ---"
$PY - <<'PYEOF'
import numpy, cv2, albumentations
print("numpy         ", numpy.__version__)
print("cv2           ", cv2.__version__)
print("albumentations", albumentations.__version__)
PYEOF
echo
echo "--- pip check（依赖冲突扫描）---"
$PY -m pip check 2>&1 | tail -10
echo
echo "--- 回归：项目 ultralytics 导入 ---"
cd /3250410011/root/rivermind-data/MutilModel_3485988898
NO_ALBUMENTATIONS_UPDATE=1 $PY -c "import ultralytics, torch, cv2, numpy; print('OK ultralytics', ultralytics.__version__, '| cv2', cv2.__version__, '| numpy', numpy.__version__, '| torch cuda', torch.cuda.is_available())" 2>&1 | grep -vE "FutureWarning|warnings.warn|def forward|def backward|check_for_updates|UserWarning" | tail -6
