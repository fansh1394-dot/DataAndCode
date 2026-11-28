# -*- coding: utf-8 -*-
"""本地逻辑单测：GatedReliabilityFusion
1) 初始 g 应恒为 0.5（zero-init gate logits）
2) base='rgb' 时 fused = 0.5*(rgb+ir)（恰为凸组合中性点），base='mean' 时亦同=0.5*(rgb+ir)
3) 前向可跑通、形状正确、梯度可回传
4) gate='pixel' 也能跑通
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "MutilModel_3485988898"))
import torch
from ultralytics.nn.mm.gated_fusion import GatedReliabilityFusion

torch.manual_seed(0)

def check(base, gate):
    m = GatedReliabilityFusion([64, 64], 64, max_offset=0.0, base=base, gate=gate).eval()
    x = [torch.randn(2, 64, 16, 16), torch.randn(2, 64, 16, 16)]
    with torch.no_grad():
        y = m(x)
    # 手动复算期望值（offset=0 → warp 为恒等，proj 为 Conv，gate 恒 0.5）
    rgb = m.rgb_proj(x[0]); ir = m.ir_proj(x[1])
    if base == "mean":
        base_feat = 0.5 * (rgb + ir)
    else:
        base_feat = rgb
    g = 0.5
    fused = base_feat + g * (ir - rgb)
    exp = m.out(fused)
    diff = (y - exp).abs().max().item()
    print(f"base={base:5s} gate={gate:7s} out.shape={tuple(y.shape)} "
          f"gate_mean={m.last_gate_mean.item():.4f} max|hand-exp|={diff:.2e}")
    assert abs(m.last_gate_mean.item() - 0.5) < 1e-6, "初始 gate 均值应为 0.5"
    assert diff < 1e-5, "与手算期望不一致"
    # 梯度可回传
    m.train()
    y2 = m([torch.randn(2, 64, 16, 16, requires_grad=True), torch.randn(2, 64, 16, 16)])
    y2.sum().backward()
    gw = m.gate[-1].weight.grad
    assert gw is not None and torch.isfinite(gw).all(), "gate 梯度异常"

check("rgb", "channel")
check("mean", "channel")
check("rgb", "pixel")

# zero-init 断言：gate 末层权重与偏置必须为 0
m = GatedReliabilityFusion([64, 64], 64)
assert torch.count_nonzero(m.gate[-1].weight) == 0 and torch.count_nonzero(m.gate[-1].bias) == 0
assert torch.count_nonzero(m.offset[-1].weight) == 0 and torch.count_nonzero(m.offset[-1].bias) == 0
print("ALL OK: zero-init 生效；初始 g=0.5；前向/反向/两种 base/两种 gate 均通过")
