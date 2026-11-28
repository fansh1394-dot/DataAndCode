#!/bin/bash
# 环境与数据体检脚本（在新服务器上运行）
set +e
echo "===== 1) 数据完整性 ====="
D=/3250410011/root/rivermind-data
cd "$D/uav_data_v2" || exit 1
echo "--- data.yaml ---"; cat data.yaml
echo "--- 各 split 计数 ---"
for s in train val test; do
  printf "images/%s: %s\n" "$s" "$(ls images/$s 2>/dev/null | wc -l)"
  printf "images_ir/%s: %s\n" "$s" "$(ls images_ir/$s 2>/dev/null | wc -l)"
  printf "labels/%s: %s\n" "$s" "$(ls labels/$s 2>/dev/null | wc -l)"
  printf "labels_ir/%s: %s\n" "$s" "$(ls labels_ir/$s 2>/dev/null | wc -l)"
done
echo "--- metadata ---"; ls -la metadata/
echo "--- 目录体积 ---"; du -sh images labels images_ir labels_ir metadata 2>/dev/null

echo; echo "===== 2) 关键文件存在性 ====="
ls -la "$D/uav_data_v2/frame_kinds.json" 2>/dev/null
ls -la "$D/MutilModel_3485988898/train_full.py" 2>/dev/null
ls -la "$D/MutilModel_3485988898/ultralytics/__init__.py" 2>/dev/null
ls -d "$D/MutilModel_3485988898/ResTest"/v2_* 2>/dev/null | wc -l

echo; echo "===== 3) 系统 ====="
cat /etc/os-release | head -2
uname -r
echo "--- CUDA toolkit ---"
ls -d /usr/local/cuda* 2>/dev/null
which nvcc || echo "nvcc NOT in PATH"
echo "--- GPU ---"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo; echo "===== 4) Python 环境 ====="
echo "system python3: $(python3 --version 2>&1)"
echo "--- conda/mamba ---"
ls -d /opt/conda /root/miniconda3 /root/anaconda3 /opt/miniconda3 2>/dev/null || echo "no conda dir found"
command -v conda || echo "conda NOT in PATH"
for p in /opt/conda/bin/python /usr/bin/python3 /root/miniconda3/bin/python; do
  [ -x "$p" ] && echo "FOUND: $p -> $($p --version 2>&1)"
done

echo; echo "===== 5) 项目依赖探测（逐个 python 解释器）====="
for PY in /opt/conda/bin/python /usr/bin/python3; do
  [ -x "$PY" ] || continue
  echo "### $PY"
  "$PY" - <<'PYEOF'
import importlib, sys
mods = ["torch","torchvision","numpy","cv2","yaml","PIL","scipy","tqdm","matplotlib",
        "pandas","seaborn","psutil","requests","timm","einops","ultralytics"]
print("python", sys.version.split()[0])
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  OK  {m:12s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  MISS {m:12s} {type(e).__name__}: {e}")
try:
    import torch
    print("  torch.cuda.available:", torch.cuda.is_available())
    print("  torch.version.cuda:", torch.version.cuda)
    print("  cudnn:", torch.backends.cudnn.version())
    if torch.cuda.is_available():
        print("  device0:", torch.cuda.get_device_name(0))
        x = torch.randn(256,256, device="cuda")
        print("  cuda matmul ok:", float((x@x).sum()) is not None)
        # AMP 自检（记忆：3090 上 AMP 不通过，4090D 需实测）
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                y = x @ x
            print("  AMP autocast ok:", y.dtype)
        except Exception as e:
            print("  AMP autocast FAIL:", e)
except Exception as e:
    print("  torch import FAIL:", e)
PYEOF
done
