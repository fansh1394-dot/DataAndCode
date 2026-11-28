"""DFSC 设备不一致缺陷的定向探针（只读，不修改仓库）。

复现服务器上 S3 冒烟训练中每轮都出现的
    WARNING ⚠️ DFSC 计算失败，本次跳过:
    RuntimeError: indices should be either on cpu or on the same device as the indexed tensor (cpu)

触发条件：多模态 preprocess_batch 只把 batch["img"] 搬到 device，标签张量
（bboxes / bboxes_ir）留在 CPU；而 DFSCLoss 用 device 上的 sel_rgb/sel_ir 去索引
centers_*，于是崩溃并被 DualHeadFusionCriterion 吞成 warning，整轮跳过。

本探针同时验证：
  A. 旧写法（只转 dtype）确实复现崩溃；
  B. 新写法（同时转 device/dtype）正常返回有限值且可反传。
"""

import torch

from ultralytics.nn.mm.dual_loss import DFSCLoss


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[probe] torch = {torch.__version__}")
    print(f"[probe] device = {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    torch.manual_seed(0)

    # 特征图在 device 上（训练时 head 输出必然在 device 上）
    feat_rgb = torch.randn(2, 8, 20, 20, device=dev, requires_grad=True)
    feat_ir = torch.randn(2, 8, 20, 20, device=dev, requires_grad=True)

    # 标签张量刻意留在 CPU —— 复现 collate 的真实行为
    boxes_rgb_norm = torch.tensor([[0.50, 0.50, 0.10, 0.10], [0.30, 0.70, 0.08, 0.08]], dtype=torch.float32)
    boxes_ir_norm = torch.tensor([[0.55, 0.45, 0.10, 0.10], [0.35, 0.65, 0.08, 0.08]], dtype=torch.float32)
    batch_idx = torch.tensor([0.0, 1.0])
    valid = torch.tensor([True, True])

    print(f"[probe] boxes_rgb_norm.device = {boxes_rgb_norm.device}")
    print(f"[probe] feat_rgb.device       = {feat_rgb.device}")

    # ---- A. 旧写法：只 .to(dtype)，device 仍是 CPU ----
    sel = (batch_idx.to(dev) == 0)
    centers_old = boxes_rgb_norm[:, :2].to(feat_rgb.dtype)  # 旧代码：只转 dtype
    try:
        _ = centers_old[sel]
        print("[probe] A. OLD '.to(dtype)'          -> OK (未复现，环境可能无 CUDA)")
    except Exception as exc:
        print(f"[probe] A. OLD '.to(dtype)'          -> FAIL: {type(exc).__name__}: {exc}")

    # ---- B. 新写法：同时归一化 device/dtype ----
    centers_new = boxes_rgb_norm[:, :2].to(device=feat_rgb.device, dtype=feat_rgb.dtype)
    try:
        picked = centers_new[sel]
        print(f"[probe] B. NEW '.to(device, dtype)'  -> OK, picked.shape={tuple(picked.shape)}, device={picked.device}")
    except Exception as exc:
        print(f"[probe] B. NEW '.to(device, dtype)'  -> FAIL: {type(exc).__name__}: {exc}")
        raise SystemExit(1)

    # ---- C. 完整 DFSCLoss：修复后应返回有限值且可反传 ----
    dfs = DFSCLoss(mode="cls", temperature=1.0).to(dev)
    try:
        val = dfs(
            feat_rgb,
            feat_ir,
            boxes_rgb_norm,
            boxes_ir_norm,
            batch_idx_rgb=batch_idx,
            batch_idx_ir=batch_idx,
            valid_rgb=valid,
            valid_ir=valid,
        )
        print(f"[probe] C. DFSCLoss.forward -> OK, value={float(val):.6f}, "
              f"finite={bool(torch.isfinite(val))}, grad_fn={type(val.grad_fn).__name__}")
        val.backward()
        ok_grad = (
            feat_rgb.grad is not None and torch.isfinite(feat_rgb.grad).all()
            and feat_ir.grad is not None and torch.isfinite(feat_ir.grad).all()
        )
        print(f"[probe] C. gradients finite on both branches = {bool(ok_grad)}")
        if not (bool(torch.isfinite(val)) and ok_grad):
            raise SystemExit(1)
    except Exception as exc:
        print(f"[probe] C. DFSCLoss.forward -> FAIL: {type(exc).__name__}: {exc}")
        raise SystemExit(1)

    # ---- D. 无效模态帧必须被跳过（语义回归）----
    val_invalid = dfs(
        feat_rgb.detach(), feat_ir.detach(),
        boxes_rgb_norm, boxes_ir_norm,
        batch_idx_rgb=batch_idx, batch_idx_ir=batch_idx,
        valid_rgb=torch.tensor([False, False]), valid_ir=torch.tensor([True, True]),
    )
    print(f"[probe] D. all-invalid-rgb -> value={float(val_invalid):.8f} (应为 0)")
    if abs(float(val_invalid)) > 1e-8:
        print("[probe] D. FAIL: 无效模态未被跳过")
        raise SystemExit(1)

    print("[probe] RESULT: ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()