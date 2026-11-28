#!/bin/bash
PY=/opt/conda/envs/rivermind/bin/python
echo "--- install albumentations ---"
$PY -m pip install 'albumentations>=1.4,<2.0' 2>&1 | tail -6
echo "--- verify albumentations ---"
$PY -c "import albumentations as A; print('albumentations', A.__version__)"
echo "--- verify all key imports ---"
$PY - <<'PYEOF'
import importlib
for m in ["numpy","cv2","yaml","PIL","scipy","tqdm","matplotlib","pandas","seaborn","psutil","timm","einops","thop","albumentations","torch"]:
    try:
        mod = importlib.import_module(m)
        print(f"  OK   {m:14s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  MISS {m:14s} {type(e).__name__}: {e}")
PYEOF
