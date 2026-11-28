"""队列进入候选前的数值检查；不产生训练结果，不占用训练GPU。"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.environ["MM_PROJ"])
torch.set_num_threads(4)


def test_scale():
    from ultralytics.utils.tal import TaskAlignedAssigner
    from ultralytics.utils.metrics import bbox_iou
    from seq_methods import TinyRankingAssigner

    scores = torch.tensor([[[0.7], [0.8], [0.6], [0.9]]])
    pred = torch.tensor([[[8., 8., 17., 17.], [11., 10., 19., 18.], [25., 24., 53., 55.], [30., 29., 61., 61.]]])
    gt = torch.tensor([[[10., 10., 18., 18.], [24., 24., 56., 56.]]])
    labels = torch.zeros(1, 2, 1)
    mask = torch.ones(1, 2, 4, dtype=torch.bool)
    base = TaskAlignedAssigner(num_classes=1, alpha=0.5, beta=6, metric="iou")
    variant = TinyRankingAssigner(num_classes=1, alpha=0.5, beta=6, metric="iou")
    for obj in (base, variant):
        obj.bs, obj.n_max_boxes = 1, 2
    ba, bo = base.get_box_metrics(scores, pred, labels, gt, mask)
    va, vo = variant.get_box_metrics(scores, pred, labels, gt, mask)
    assert torch.equal(ba[:, 1], va[:, 1]) and torch.equal(bo[:, 1], vo[:, 1]), "large GT changed"
    assert not torch.equal(ba[:, 0], va[:, 0]), "tiny ranking did not change"
    expected = bbox_iou(gt[:, :1].expand(-1, 4, -1), pred, xywh=False).squeeze(-1)
    assert torch.allclose(vo[:, 0], expected, atol=1e-7), "tiny quality no longer true IoU"
    return "large_unchanged_tiny_rank_changed_quality_true_iou"


def test_geometry():
    from seq_geo import install
    from ultralytics.data.multimodal_augment import MultiModalAsyncPerturb
    from ultralytics.utils.instance import Instances

    install()
    image = np.zeros((64, 64, 6), np.uint8)
    image[20:28, 20:28, :] = 255
    ir = Instances(np.array([[20, 20, 28, 28]], np.float32), bbox_format="xyxy", normalized=False)
    rgb = copy.deepcopy(ir)
    labels = {"img": image, "instances": rgb, "instances_ir": ir, "cls": np.array([[0.]], np.float32), "cls_ir": np.array([[0.]], np.float32)}
    rngstate = random.getstate()
    random.seed(20261125)
    try:
        result = MultiModalAsyncPerturb(p=1, translate_px=(2, 2), rotate_deg=(0, 0), target="x")(labels)
    finally:
        random.setstate(rngstate)
    assert np.array_equal(result["img"][:, :, :3], image[:, :, :3])
    assert np.array_equal(result["instances"].bboxes, np.array([[20, 20, 28, 28]]))
    y, x = np.where((result["img"][:, :, 3] == 255))
    expected = np.array([[x.min(), y.min(), x.max() + 1, y.max() + 1]])
    assert np.array_equal(result["instances_ir"].bboxes, expected)
    return "rgb_fixed_ir_image_and_label_same_translation"


def test_area_ignore():
    from evaluate import coco_summary

    sample = [{"gt": [[0, 0, 8, 8], [100, 100, 140, 140]], "gt_cls": [0, 0],
               "pred": [[100, 100, 140, 140], [0, 0, 8, 8]], "conf": [0.99, 0.9], "pred_cls": [0, 0]}]
    result = coco_summary(sample)
    assert result["lt16"]["AP50_95"] > 0.99999, "out-of-bucket large detection became false positive"
    assert result["all"]["AP50_95"] > 0.99999
    return "coco_area_ignore_preserves_correct_large_predictions"


def test_distill_mask():
    import seq_methods as methods

    class Head(torch.nn.Module):
        def forward(self, xs):
            return xs

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            holder = torch.nn.Module()
            holder.fuse_detect = Head()
            self.model = torch.nn.ModuleList([holder])

        def forward(self, image):
            feat = torch.arange(4, device=image.device).float()[None, :, None, None].expand(len(image), 4, 100, 100)
            self.model[-1].fuse_detect([feat])
            boxes = image.new_tensor([395, 395, 405, 405, 0.9, 0]).view(1, 1, 6).expand(len(image), -1, -1)
            return {"fuse": (boxes, {})}

    teacher = Model().eval()
    holder = torch.nn.Module()
    holder.criterion = type("Progress", (), {"updates": 10})()
    original = methods.teacher_for
    methods.teacher_for = lambda _: teacher
    feature = torch.randn(1, 4, 80, 80, requires_grad=True)
    batch = {"img": torch.zeros(1, 6, 640, 640), "bboxes": torch.tensor([[0.5, 0.5, 0.0125, 0.0125]]), "batch_idx": torch.tensor([0])}
    try:
        loss = methods.selected_distill(holder, batch, feature)
        assert torch.isfinite(loss) and loss > 0
        loss.backward()
        grad = feature.grad.abs().sum(1)[0]
        assert grad[37:43, 37:43].sum() > 0 and grad[:30].sum() == 0 and grad[50:].sum() == 0
        teacher_param_grads = [p.grad for p in teacher.parameters()]
        assert not any(g is not None for g in teacher_param_grads)
    finally:
        methods.teacher_for = original
    return "reliable_p3_foreground_gradients_only_frozen_teacher"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("scale-v2", "selective-distill", "all"), default="all")
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    checks = [test_geometry(), test_area_ignore()]
    if args.method in ("scale-v2", "all"):
        checks.append(test_scale())
    if args.method in ("selective-distill", "all"):
        checks.append(test_distill_mask())
    result = {"status": "passed", "method": args.method, "checks": checks}
    Path(args.run, "status", "smoke_" + args.method + ".json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
