#!/bin/bash
# 训练环境就绪性预测试（在新服务器 conda rivermind 环境上运行）
set +e
PY=/opt/conda/envs/rivermind/bin/python
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898
DATA=/root/rivermind-data/uav_data_v2

echo "################ 1) 数据契约校验 ################"
cd "$PROJ" && "$PY" ../scripts/test_non_aligned_contract.py --data-root "$DATA" 2>&1 | tail -20
echo "contract_exit=${PIPESTATUS[0]}"

echo; echo "################ 2) 数据集载入冒烟（YOLO 数据层）################"
cd "$PROJ" && "$PY" - <<'PYEOF' 2>&1 | tail -30
import sys
sys.path.insert(0, "/3250410011/root/rivermind-data/MutilModel_3485988898")
from ultralytics.data.build import build_yolo_dataset
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
import yaml, pathlib
data = yaml.safe_load(open("/root/rivermind-data/uav_data_v2/data.yaml"))
print("data.yaml keys:", list(data.keys()))
print("path:", data.get("path"))
print("modality:", data.get("modality"), "labels:", data.get("labels"))
# 直接检查 train 图像可被读取
import cv2, os
tr = "/root/rivermind-data/uav_data_v2/images/train"
f = sorted(os.listdir(tr))[0]
img = cv2.imread(os.path.join(tr, f))
print("sample rgb:", f, "shape", None if img is None else img.shape)
imr = "/root/rivermind-data/uav_data_v2/images_ir/train"
img2 = cv2.imread(os.path.join(imr, f))
print("sample ir :", f, "shape", None if img2 is None else img2.shape)
print("DATASET_LOAD_OK")
PYEOF
echo "dataset_exit=$?"

echo; echo "################ 3) 模型构建 + 前向 + 损失反传（双流 dual-fusion-gated）################"
cd "$PROJ" && HD=1 "$PY" - <<'PYEOF' 2>&1 | tail -40
import os, sys, torch
os.environ["YOLO_VERBOSE"] = "false"
sys.path.insert(0, "/3250410011/root/rivermind-data/MutilModel_3485988898")
from ultralytics import YOLOMM

yaml_path = "ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-dual-fusion-gated.yaml"
print("building:", yaml_path)
model = YOLOMM(yaml_path)
net = model.model
net.train()
print("model built. params:", sum(p.numel() for p in net.parameters()))

dev = "cuda:0"
net = net.to(dev).float()
B, H, W = 2, 320, 320
x = torch.randn(B, 6, H, W, device=dev)
batch = {
    "img": x,
    "bboxes": torch.tensor([[0.5,0.5,0.1,0.1],[0.3,0.3,0.08,0.08]], device=dev),
    "cls": torch.zeros(2,1, device=dev),
    "batch_idx": torch.tensor([0.,1.], device=dev),
    "bboxes_ir": torch.tensor([[0.48,0.52,0.1,0.1],[0.31,0.29,0.08,0.08]], device=dev),
    "cls_ir": torch.zeros(2,1, device=dev),
    "batch_idx_ir": torch.tensor([0.,1.], device=dev),
    "valid_rgb": torch.tensor([True,True], device=dev),
    "valid_ir": torch.tensor([True,True], device=dev),
    "frame_kind": torch.tensor([0,0], device=dev),
}
net.args.mm_gate_reg_weight = 0.1
net.args.mm_gate_reg_target = 0.15
net.args.mm_dfs_weight = 0.1
net.args.mm_dual_w_fuse_ir = 1.0
crit = net.init_criterion()
print("criterion:", type(crit).__name__)
out = net(batch["img"])
print("forward out keys:", list(out.keys()) if isinstance(out, dict) else type(out))
loss_vec, loss_items = net.loss(batch)
print("loss_vec:", loss_vec.shape, "loss_items:", loss_items.shape)
loss_vec.sum().backward()
g = sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
print("total grad abs-sum:", g)
print("last_gate_reg:", getattr(crit, "last_gate_reg", None))
print("last_dfs:", getattr(crit, "last_dfs", None))
assert loss_vec.numel() > 0 and g > 0, "反传失败"
print("MODEL_LOSS_BACKWARD_OK")
PYEOF
echo "model_exit=$?"

echo; echo "################ 4) 环境自检脚本 tools/check_min_env.py ################"
cd "$PROJ" && timeout 240 "$PY" tools/check_min_env.py 2>&1 | tail -30
echo "checkminenv_exit=$?"
