#!/bin/bash
# ============================================================
# 新服务器（RTX 4090 D / driver 550.100 / CUDA 12.4）双光谱训练环境搭建
# 目标：Python 3.10 + torch 2.4.1+cu121 + 项目全部依赖
# 用法：  bash setup_env.sh            # 完整安装
#         bash setup_env.sh --verify   # 仅验证已装环境
# ============================================================
set -euo pipefail

ENV_NAME="rivermind"
CONDA=/opt/conda/bin/conda
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898
# 显式指定单索引，覆盖 /opt/conda/pip.conf 中不可达的 pypi.ngc.nvidia.com extra-index
PIP_INDEX="--index-url https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn"

log() { echo -e "\n===== $* =====\n"; }

if [ "${1:-}" = "--verify" ]; then
  shift
  PY=/opt/conda/envs/${ENV_NAME}/bin/python
else
  log "1) 创建 conda 环境 ${ENV_NAME} (python=3.10)"
  if $CONDA env list | grep -q "^${ENV_NAME} "; then
    echo "环境 ${ENV_NAME} 已存在，跳过创建"
  else
    $CONDA create -y -n ${ENV_NAME} python=3.10
  fi
  PY=/opt/conda/envs/${ENV_NAME}/bin/python

  log "2) 升级 pip / setuptools / wheel"
  $PY -m pip install --upgrade pip setuptools wheel $PIP_INDEX

  log "3) 安装 PyTorch 2.4.1 + cu121（匹配 driver 550 / sm_89）"
  $PY -m pip install torch==2.4.1 torchvision==0.19.1 \
      --index-url https://download.pytorch.org/whl/cu121 || {
    echo "[警告] PyTorch 官方源失败，回退清华镜像";
    $PY -m pip install torch==2.4.1 torchvision==0.19.1 $PIP_INDEX
  }

  log "4) 安装项目运行依赖"
  $PY -m pip install \
      "numpy<2.0" \
      opencv-python \
      "PyYAML>=6.0" \
      pillow \
      "scipy>=1.10" \
      "tqdm>=4.62" \
      matplotlib \
      "pandas>=2.0" \
      seaborn \
      psutil \
      requests \
      timm \
      einops \
      thop \
      gpustat \
      $PIP_INDEX
fi

log "5) 验证 torch / CUDA / cuDNN"
$PY - <<'PYEOF'
import sys, torch
print("python     :", sys.version.split()[0])
print("torch      :", torch.__version__)
print("torch.cuda :", torch.version.cuda)
print("cudnn      :", torch.backends.cudnn.version())
print("available  :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device     :", torch.cuda.get_device_name(0))
    print("capability :", torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda")
    print("matmul ok  :", bool((x @ x).sum().item()) or True)
    with torch.autocast("cuda", dtype=torch.float16):
        y = x @ x
    print("AMP ok     :", y.dtype)
PYEOF

log "6) 验证其余依赖导入"
$PY - <<'PYEOF'
import importlib
for m in ["numpy","cv2","yaml","PIL","scipy","tqdm","matplotlib","pandas","seaborn","psutil","timm","einops","thop"]:
    try:
        mod = importlib.import_module(m)
        print(f"  OK   {m:10s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  MISS {m:10s} {type(e).__name__}: {e}")
PYEOF

log "7) 验证项目 ultralytics 可导入（从项目根，非 pip 包）"
cd "$PROJ" && $PY -c "import ultralytics; print('ultralytics', ultralytics.__version__, 'from', ultralytics.__file__)"

echo -e "\n环境搭建完成。激活方式："
echo "  source /opt/conda/etc/profile.d/conda.sh && conda activate ${ENV_NAME}"
echo "  或直接用解释器： /opt/conda/envs/${ENV_NAME}/bin/python"
