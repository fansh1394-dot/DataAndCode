# -*- coding: utf-8 -*-
"""临时探针：确认服务器 torch 上 mask_gt 相关 dtype 语义，验证 dual_loss.py 修复前提。

只读、无副作用，不触碰任何训练数据。
"""
import torch


def main() -> None:
    print("[probe] torch =", torch.__version__)
    print("[probe] cuda_available =", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("[probe] device =", torch.cuda.get_device_name(0))

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 复刻 dual_loss._prepare_targets 里的 gt_bboxes -> mask_gt 生成方式
    gt_bboxes = torch.rand(2, 3, 4, device=dev)
    mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
    print("[probe] mask_gt.dtype after .gt_(0.0) =", mask_gt.dtype)

    valid_mask = torch.tensor([True, False], device=dev)

    # 旧写法：mask_gt & valid_mask[:, None, None]
    try:
        _ = mask_gt & valid_mask[:, None, None]
        print("[probe] OLD '&'            -> OK")
    except Exception as exc:  # noqa: BLE001
        print("[probe] OLD '&'            -> FAIL:", type(exc).__name__, exc)

    # 新写法：两侧都 .bool()
    try:
        out = mask_gt.bool() & valid_mask[:, None, None].bool()
        print("[probe] NEW '.bool() & .bool()' -> OK, dtype =", out.dtype)
        print("[probe] NEW values =", out.view(2, -1).tolist())
    except Exception as exc:  # noqa: BLE001
        print("[probe] NEW '.bool() & .bool()' -> FAIL:", type(exc).__name__, exc)

    # 确认 .gt_(0.0) 返回值语义与 .bool() 一致（0 -> False，非0 -> True）
    zero_row = torch.zeros(1, 3, 4, device=dev)
    zero_mask = zero_row.sum(2, keepdim=True).gt_(0.0)
    print("[probe] all-zero row -> mask_gt:", zero_mask.bool().view(-1).tolist())


if __name__ == "__main__":
    main()
