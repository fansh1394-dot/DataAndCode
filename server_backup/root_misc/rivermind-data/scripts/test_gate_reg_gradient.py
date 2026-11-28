"""C1 门控激活正则 (L_gate) 的梯度回流自检。

用途：验证 GatedReliabilityFusion 暴露的 `_gate_raw` 确实能让
`relu(target - std(g))^2` 的梯度回传到 gate 分支（若误用 detach 版本则恒为 0）。

运行：在含 torch 的环境（服务器 / GPU 机器）执行
    python scripts/test_gate_reg_gradient.py
不依赖 ultralytics 完整包，仅加载 gated_fusion 模块。
"""

import importlib.util
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
# 兼容两种部署布局：
#   本地/仓库  <root>/scripts/test_*.py 且 <root>/MutilModel_3485988898/ultralytics/...
#   服务器    <root>/MutilModel_3485988898/scripts/test_*.py 且同级 ultralytics/...
_CANDIDATES = (_HERE.parent / "MutilModel_3485988898", _HERE.parent)


def _resolve_repo() -> Path:
    for cand in _CANDIDATES:
        if (cand / "ultralytics" / "nn" / "mm" / "gated_fusion.py").is_file():
            return cand
    raise FileNotFoundError(
        "找不到 ultralytics/nn/mm/gated_fusion.py，尝试过: "
        + ", ".join(str(c) for c in _CANDIDATES)
    )


def _load_gated_fusion():
    repo = _resolve_repo()
    # gated_fusion 依赖 ultralytics.nn.modules.conv.Conv，需先让 repo 可导入
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location(
        "gf_probe", str(repo / "ultralytics" / "nn" / "mm" / "gated_fusion.py")
    )
    gf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gf)
    return gf.GatedReliabilityFusion


def main() -> int:
    G = _load_gated_fusion()
    m = G([8, 8], 8)
    rgb = torch.randn(2, 8, 16, 16, requires_grad=True)
    ir = torch.randn(2, 8, 16, 16, requires_grad=True)

    out = m([rgb, ir])
    print(f"out shape        : {tuple(out.shape)}")
    print(f"_gate_raw is set : {m._gate_raw is not None}")
    print(f"gate std (init)  : {float(m.last_gate_std):.6f}")

    # 复刻 DualHeadFusionCriterion._gate_activation_reg 的核心表达式
    target = 0.15
    reg = torch.relu(target - m._gate_raw.float().std()) ** 2
    reg.backward()

    gw = m.gate[-1].weight.grad
    grad_sum = float(gw.abs().sum()) if gw is not None else 0.0
    print(f"gate last-conv grad abs-sum: {grad_sum:.6e}")

    ok = gw is not None and grad_sum > 0.0
    print("C1 GRADIENT OK" if ok else "C1 GRADIENT FAIL: L_gate 未回流到 gate 分支")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
