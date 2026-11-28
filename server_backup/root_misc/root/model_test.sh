#!/bin/bash
# 修正版：模型构建 + 前向 + 损失反传（含 C1 门控正则 / DFSC / fuse_ir 监督）
set +e
PY=/opt/conda/envs/rivermind/bin/python
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898
cd "$PROJ" || exit 1
"$PY" - <<'PYEOF' 2>&1 | grep -vE "FutureWarning|warnings.warn|def forward\(ctx|def backward\(ctx|@torch" | tail -50
import os, sys, torch
os.environ["YOLO_VERBOSE"] = "false"
sys.path.insert(0, "/3250410011/root/rivermind-data/MutilModel_3485988898")
from ultralytics import YOLOMM
from ultralytics.utils import DEFAULT_CFG_DICT

yaml_path = "ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-dual-fusion-gated.yaml"
print("building:", yaml_path)
model = YOLOMM(yaml_path)
net = model.model
net.train()
print("model built. params:", sum(p.numel() for p in net.parameters()))

# 通过 args 字典注入（net.args 是 dict）
for k, v in dict(
    mm_dual_w_rgb=1.0, mm_dual_w_ir=1.0, mm_dual_w_fuse=1.0, mm_dual_w_fuse_ir=1.0,
    mm_dual_w_fuse_ir_consist=0.0, mm_dual_w_fuse_ir_distill=0.0,
    mm_dfs_weight=0.1, mm_dfs_mode="cls", mm_dfs_temperature=1.0,
    mm_dual_consist_weight=0.0,
    mm_gate_reg_weight=0.1, mm_gate_reg_target=0.15,
).items():
    net.args[k] = v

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
crit = net.init_criterion()
print("criterion:", type(crit).__name__, "branches:", getattr(crit, "branch_names", None))
out = net(batch["img"])
print("forward out keys:", list(out.keys()) if isinstance(out, dict) else type(out))
loss_vec, loss_items = net.loss(batch)
print("loss_vec:", tuple(loss_vec.shape), "loss_items:", tuple(loss_items.shape))
loss_vec.sum().backward()
g = sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
print("total grad abs-sum: %.4f" % g)
print("last_gate_reg:", getattr(crit, "last_gate_reg", None))
print("last_dfs:", getattr(crit, "last_dfs", None))

# 单独验证 C1：gate 分支是否拿到梯度
from ultralytics.nn.mm.gated_fusion import GatedReliabilityFusion
gate_grad = 0.0
n_gate = 0
for m in net.modules():
    if isinstance(m, GatedReliabilityFusion):
        n_gate += 1
        if m.gate[-1].weight.grad is not None:
            gate_grad += float(m.gate[-1].weight.grad.abs().sum())
print(f"gated layers: {n_gate}, gate-conv grad abs-sum: {gate_grad:.6e}")
assert loss_vec.numel() > 0 and g > 0, "反传失败"
print("MODEL_LOSS_BACKWARD_OK")
PYEOF
echo "model_exit=$?"
