#!/bin/bash
set +e
echo "===== conda python / pip ====="
/opt/conda/bin/python --version 2>&1
/opt/conda/bin/pip --version 2>&1
echo "--- conda envs ---"
/opt/conda/bin/conda env list 2>&1
echo
echo "===== 关键依赖包 (pip list) ====="
/opt/conda/bin/pip list 2>/dev/null | grep -iE 'torch|numpy|opencv|ultralytics|timm|einops|scipy|pillow|pyyaml|tqdm|matplotlib|pandas|seaborn|psutil|thop|hydra|mamba|ninja'
echo
echo "===== 导入探测 (带超时) ====="
timeout 180 /opt/conda/bin/python - <<'PYEOF'
import importlib, sys
print("python", sys.version.split()[0])
print("prefix", sys.prefix)
for m in ["numpy","cv2","yaml","PIL","scipy","tqdm","matplotlib","pandas","seaborn","psutil","requests","timm","einops"]:
    try:
        mod = importlib.import_module(m)
        print(f"  OK   {m:12s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  MISS {m:12s} {type(e).__name__}: {e}")
print("--- torch ---")
try:
    import torch
    print("  torch", torch.__version__)
    print("  torch.version.cuda", torch.version.cuda)
    print("  cuda.is_available", torch.cuda.is_available())
    print("  cudnn", torch.backends.cudnn.version())
    if torch.cuda.is_available():
        print("  device0", torch.cuda.get_device_name(0))
except Exception as e:
    print("  torch import FAIL:", type(e).__name__, e)
PYEOF
echo "exit=$?"
