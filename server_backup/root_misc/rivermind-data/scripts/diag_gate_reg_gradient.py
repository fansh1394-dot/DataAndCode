"""诊断：为什么 L_gate 在 zero-init 处梯度为 0，并验证正确写法。

假设：gate 末层 zero-init → gate 张量处处相等 → std(g) 关于参数在常量点处
梯度为 0（std 是均值的凸函数，在常量输入处达到最小值，梯度向量为 0）。
因此 `relu(target - std(g))^2` 在初始化点**既无梯度也无方向**，门控永远不动。

本脚本对比三种正则的可微性，给出可用方案。
"""
import importlib.util, sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
_CANDS = (HERE.parent / "MutilModel_3485988898", HERE.parent)
REPO = next(c for c in _CANDS if (c / "ultralytics" / "nn" / "mm" / "gated_fusion.py").is_file())
sys.path.insert(0, str(REPO))
from ultralytics.nn.modules.conv import Conv

spec = importlib.util.spec_from_file_location("gf", str(REPO / "ultralytics" / "nn" / "mm" / "gated_fusion.py"))
gf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gf)
G = gf.GatedReliabilityFusion


def grad_sum(reg_fn, perturb=0.0):
    torch.manual_seed(0)
    m = G([8, 8], 8)
    if perturb:
        with torch.no_grad():
            m.gate[-1].weight.add_(torch.randn_like(m.gate[-1].weight) * perturb)
            m.gate[-1].bias.add_(torch.randn_like(m.gate[-1].bias) * perturb)
    m.zero_grad()
    m([torch.randn(2, 8, 16, 16), torch.randn(2, 8, 16, 16)])
    torch.relu(0.15 - reg_fn(m)).backward()   # 形式统一
    gw = m.gate[-1].weight.grad
    return float(gw.abs().sum()) if gw is not None else 0.0, float(m.last_gate_std)


print("=== A) 当前实现: relu(target - std(g))^2（zero-init）===")
g0, s0 = grad_sum(lambda m: m._gate_raw.float().std())
print(f"  grad={g0:.3e}  std={s0:.6f}")

print("=== B) 同上但 gate 末层轻微扰动（打破对称）===")
gb, sb = grad_sum(lambda m: m._gate_raw.float().std(), perturb=0.01)
print(f"  grad={gb:.3e}  std={sb:.6f}")

print("=== C) 改用 channel-mean 偏差的方差: mean((g - mean)^2) 的替代——")
print("       直接用 per-pixel 与 batch 均值的偏差 L1（在常量点梯度非零）===")
gc, sc = grad_sum(lambda m: (m._gate_raw - m._gate_raw.mean()).abs().mean())
print(f"  grad={gc:.3e}  std={sc:.6f}")
