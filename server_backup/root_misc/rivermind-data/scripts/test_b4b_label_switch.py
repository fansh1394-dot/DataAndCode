#!/usr/bin/env python3
"""B4-b 伪融合修复的单元验证：确认 _resolve_fuse_label_keys 能正确逐样本切换 RGB/IR 标签。

构造一个假 batch（2 帧：帧0 未屏蔽用 RGB，帧1 被屏蔽用 IR），直接调用 helper，
检查合并后的框/类/帧索引是否符合预期。
"""
import sys, types
import torch

sys.path.insert(0, "/3250410011/root/rivermind-data/MutilModel_3485988898")

# 只加载 helper 逻辑，避免拉起完整 ultralytics 依赖环
import importlib.util
spec = importlib.util.spec_from_file_location(
    "dl_probe", "/3250410011/root/rivermind-data/MutilModel_3485988898/ultralytics/nn/mm/dual_loss.py"
)
# dual_loss 依赖 ultralytics.utils.loss，需真实导入（服务器环境具备）
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)

# 构造最小 criterion 实例：仅取方法的 self.head 依赖
class _Head:
    def __init__(self, drop):
        self._mm_fusion_drop_per_sample = drop

class _Probe:
    _resolve_fuse_label_keys = dl.DualHeadDetectionLoss._resolve_fuse_label_keys
    def __init__(self, drop):
        self.head = _Head(drop)
        self.last_fuse_label_switched = 0

# 2 帧：帧0 有 2 个 RGB 目标 / 1 个 IR 目标；帧1 有 1 个 RGB 目标 / 3 个 IR 目标
batch = {
    "bboxes":     torch.tensor([[0.5,0.5,0.1,0.1],[0.3,0.3,0.1,0.1], [0.6,0.6,0.1,0.1]]),      # 帧0×2 + 帧1×1
    "cls":        torch.zeros(3,1),
    "batch_idx":  torch.tensor([0.,0.,1.]),
    "bboxes_ir":  torch.tensor([[0.52,0.52,0.1,0.1], [0.61,0.61,0.1,0.1],[0.35,0.35,0.1,0.1],[0.4,0.4,0.1,0.1]]),  # 帧0×1 + 帧1×3
    "cls_ir":     torch.zeros(4,1),
    "batch_idx_ir": torch.tensor([0.,1.,1.,1.]),
}

print("=== 用例1：帧0 未屏蔽，帧1 被屏蔽 ===")
p = _Probe(torch.tensor([False, True]))
bk, ck = p._resolve_fuse_label_keys(batch, "bboxes", "cls", batch_size=2)
print("返回键:", bk, ck)
mb, mc, mi = batch["__fuse_boxes__"], batch["__fuse_cls__"], batch["__fuse_batch_idx__"]
print("合并框:\n", mb)
print("合并帧索引:", mi.tolist(), " (期望: 帧0 的 2 个 RGB 框 + 帧1 的 3 个 IR 框 = [0,0,1,1,1])")
print("切换样本数:", p.last_fuse_label_switched, "(期望 1)")
ok1 = (mi.tolist() == [0,0,1,1,1]) and mb.shape[0] == 5 and p.last_fuse_label_switched == 1
print("用例1:", "PASS" if ok1 else "FAIL")

print()
print("=== 用例2：全部未屏蔽（应直接返回原键，零开销）===")
batch2 = dict(batch)
p2 = _Probe(torch.tensor([False, False]))
bk2, ck2 = p2._resolve_fuse_label_keys(batch2, "bboxes", "cls", batch_size=2)
print("返回键:", bk2, ck2, "(期望 bboxes cls)")
print("用例2:", "PASS" if (bk2, ck2) == ("bboxes", "cls") else "FAIL")

print()
print("=== 用例3：掩码为 None（未开屏蔽）===")
p3 = _Probe(None)
bk3, ck3 = p3._resolve_fuse_label_keys(dict(batch), "bboxes", "cls", batch_size=2)
print("返回键:", bk3, ck3)
print("用例3:", "PASS" if (bk3, ck3) == ("bboxes", "cls") else "FAIL")

print()
print("=== 用例4：全部被屏蔽（整批用 IR）===")
p4 = _Probe(torch.tensor([True, True]))
bk4, ck4 = p4._resolve_fuse_label_keys(dict(batch), "bboxes", "cls", batch_size=2)
mi4 = batch["__fuse_batch_idx__"] if "__fuse_batch_idx__" in batch else None
print("切换样本数:", p4.last_fuse_label_switched, "(期望 2)")
print("用例4:", "PASS" if p4.last_fuse_label_switched == 2 else "FAIL")

print()
print("ALL_PASS" if all([ok1, (bk2,ck2)==("bboxes","cls"), (bk3,ck3)==("bboxes","cls"), p4.last_fuse_label_switched==2]) else "SOME_FAIL")
