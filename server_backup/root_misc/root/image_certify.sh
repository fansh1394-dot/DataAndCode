#!/bin/bash
# 保存镜像前的最终环境认证（只读，不修改任何东西）
set +e
PY=/opt/conda/envs/rivermind/bin/python
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898

echo "############ A. 硬件 / 驱动 ############"
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv,noheader
echo "宿主机容器 OS: $(cat /etc/os-release | grep PRETTY | cut -d= -f2)"
echo "CUDA toolkit: $(ls -d /usr/local/cuda-* 2>/dev/null | tr '\n' ' ')"

echo
echo "############ B. conda 环境清单 ############"
/opt/conda/bin/conda env list
echo "--- rivermind 关键版本 ---"
NO_ALBUMENTATIONS_UPDATE=1 $PY - <<'PYEOF'
import sys
mods = ["torch","torchvision","numpy","cv2","albumentations","timm","einops","thop",
        "scipy","pandas","seaborn","matplotlib","PIL","yaml","tqdm","psutil"]
import importlib
print("python:", sys.version.split()[0])
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  {m:14s} MISSING ({type(e).__name__})")
import torch
print("cuda_available:", torch.cuda.is_available())
print("cudnn:", torch.backends.cudnn.version())
PYEOF

echo
echo "############ C. pip 依赖一致性 ############"
$PY -m pip check 2>&1 | grep -vE "^albucore|^albumentations" | head -10
echo "(albucore/albumentations 的 opencv-python-headless 提示为已知无害项：功能性 cv2 由 opencv-python 提供)"

echo
echo "############ D. 项目代码 / 数据 ############"
ls -la /root/rivermind-data
echo "--- 数据 ---"
for s in train val test; do
  printf "  %s: img=%s ir=%s lbl=%s lbl_ir=%s\n" "$s" \
    "$(ls $PROJ/../uav_data_v2/images/$s 2>/dev/null|wc -l)" \
    "$(ls $PROJ/../uav_data_v2/images_ir/$s 2>/dev/null|wc -l)" \
    "$(ls $PROJ/../uav_data_v2/labels/$s 2>/dev/null|wc -l)" \
    "$(ls $PROJ/../uav_data_v2/labels_ir/$s 2>/dev/null|wc -l)"
done
echo "--- ResTest 实验目录数 ---"
ls -d $PROJ/ResTest/*/ 2>/dev/null | wc -l
echo "--- C1 改动文件存在性 ---"
grep -l "mm_gate_reg_weight" $PROJ/train_full.py $PROJ/ultralytics/cfg/default.yaml 2>/dev/null
grep -l "_gate_activation_reg" $PROJ/ultralytics/nn/mm/dual_loss.py 2>/dev/null
grep -l "_composite_stats" $PROJ/ultralytics/nn/mm/dual_val.py 2>/dev/null

echo
echo "############ E. 残留进程 / 端口 ############"
echo "训练进程数: $(pgrep -f train_full | wc -l)  (应为 0)"
ps aux | grep -E 'python|train' | grep -v grep | grep -v jupyter-lab

echo
echo "############ F. 冒烟残留清理确认 ############"
ls -d $PROJ/ResTest/_envcheck_* 2>/dev/null || echo "无 _envcheck 残留（已清理）"
ls -d /root/*.log /tmp/*.sh 2>/dev/null | head

echo
echo "############ G. 即时训练探针（3 秒前向，确认可跑）############"
cd $PROJ
NO_ALBUMENTATIONS_UPDATE=1 timeout 120 $PY - <<'PYEOF' 2>&1 | grep -vE "FutureWarning|warnings.warn|def forward\(|def backward\(|check_for_updates|UserWarning" | tail -8
import sys, torch
sys.path.insert(0, "/3250410011/root/rivermind-data/MutilModel_3485988898")
from ultralytics import YOLOMM
m = YOLOMM("ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-dual-fusion-gated.yaml")
net = m.model.to("cuda:0").float().eval()
with torch.no_grad():
    y = net(torch.randn(1, 6, 640, 640, device="cuda:0"))
print("640x640 forward OK, branches:", list(y.keys()))
print("PROBE_PASS")
PYEOF
echo "probe_exit=$?"
