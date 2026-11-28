"""仅在本轮入口启用：极小目标排序与冻结高分辨率教师的可靠前景P3迁移。"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.tal import TaskAlignedAssigner

ORIGINAL_INIT = DetectionModel.init_criterion
ORIGINAL_LOSS = DetectionModel.loss
CAPTURE = {}
TEACHERS = {}
METHOD = "baseline"


class TinyRankingAssigner(TaskAlignedAssigner):
    """仅<16px排序采用GeoShape，质量归一化仍用真实IoU，大框逐值保持原实现。"""

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt):
        alignment, overlap = super().get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt)
        area = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).clamp_min(0).prod(-1)
        tiny = (area > 0) & (area < 16 ** 2)
        mask = mask_gt.bool() & tiny.unsqueeze(-1)
        if not mask.any():
            return alignment, overlap
        na = pd_bboxes.shape[1]
        gt = gt_bboxes[:, :, None].expand(-1, -1, na, -1)[mask]
        pred = pd_bboxes[:, None].expand(-1, self.n_max_boxes, -1, -1)[mask]
        b, g, a = mask.nonzero(as_tuple=True)
        scores = pd_scores[b, a, gt_labels[b, g, 0].long()]
        from ultralytics.utils.metrics import bbox_iou

        overlap[mask] = bbox_iou(gt, pred, xywh=False).squeeze(-1).clamp(0, 1)
        alignment[mask] = scores.pow(self.alpha) * self.geoshape_calculation(gt, pred).pow(self.beta)
        return alignment, overlap


def criterion(self):
    result = ORIGINAL_INIT(self)
    if METHOD in ("scale-v2", "joint"):
        for group in ("branch_criteria", "branch_criteria_o2o"):
            for name, loss in getattr(result, group).items():
                if name in ("fuse", "fuse_ir"):
                    loss.assigner.__class__ = TinyRankingAssigner
    return result


def capture(head, inputs):
    # v26Detect mutates its input list; keep P3 reference before that mutation.
    CAPTURE[id(head)] = inputs[0][0]


def teacher_for(student):
    key = id(student)
    if key not in TEACHERS:
        from ultralytics import YOLOMM

        proj = Path(os.environ["MM_PROJ"])
        teacher = YOLOMM(str(proj / "YOLO26/ResTest/M0_seq_b16_s0/weights/best.pt")).model
        teacher.to(next(student.parameters()).device).float().eval()
        teacher.requires_grad_(False)
        TEACHERS[key] = teacher
    return TEACHERS[key]


def selected_distill(student, batch, student_p3):
    teacher = teacher_for(student)
    head = teacher.model[-1].fuse_detect
    img = batch["img"]
    if img.shape[-2:] != (640, 640):
        raise ValueError("selective-distill v2 expects fixed 640x640 student batches")
    features = []
    predictions = []
    with torch.no_grad():
        for start in range(0, len(img), 2):
            handle = head.register_forward_pre_hook(capture)
            try:
                out = teacher(F.interpolate(img[start:start + 2], size=(800, 800), mode="bilinear", align_corners=False))
                feat = CAPTURE.pop(id(head))
                features.append(F.interpolate(feat, size=student_p3.shape[-2:], mode="bilinear", align_corners=False).detach())
                pred = out["fuse"][0]
                if pred.ndim != 3 or pred.shape[-1] != 6:
                    raise ValueError(f"unexpected v26 end2end prediction shape {tuple(pred.shape)}")
                predictions.extend(pred.detach())
            finally:
                handle.remove()
                CAPTURE.pop(id(head), None)
    teacher_p3 = torch.cat(features)
    mask = student_p3.new_zeros((len(img), 1, *student_p3.shape[-2:]))
    boxes = batch["bboxes"].to(student_p3.device)
    idx = batch["batch_idx"].to(student_p3.device).long()
    reliable = 0
    for i, box in enumerate(boxes):
        if float(torch.sqrt(box[2] * box[3]) * 640) >= 16:
            continue
        bi = int(idx[i])
        p = predictions[bi]
        p = p[(p[:, 4] >= 0.25) & (p[:, 5] == 0)]
        gt = torch.cat((box[:2] - box[2:] / 2, box[:2] + box[2:] / 2)) * 800
        if not len(p) or float(box_iou(gt[None], p[:, :4]).max()) < 0.5:
            continue
        # Object neighborhood on the stride-8 feature grid; no background transfer.
        fh, fw = student_p3.shape[-2:]
        center = box[:2] * box.new_tensor([fw, fh])
        radius = box[2:] * box.new_tensor([fw, fh]) * 0.75 + 1
        x0, y0 = (center - radius).floor().long().tolist()
        x1, y1 = (center + radius).ceil().long().tolist()
        mask[bi, :, max(0, y0):min(fh, y1), max(0, x0):min(fw, x1)] = 1
        reliable += 1
    difference = (F.normalize(student_p3.float(), dim=1) - F.normalize(teacher_p3.float(), dim=1)).square().sum(1, keepdim=True)
    loss = (difference * mask).sum() / mask.sum().clamp_min(1)
    step = int(getattr(student.criterion, "updates", 0))
    warmup = min(1.0, (step + 1) / 10)
    if not getattr(student, "_seq_distill_reported", False) and reliable:
        print(f"[selective-distill-v2] reliable tiny boxes={reliable}; foreground_cells={int(mask.sum())}; loss={float(loss.detach()):.6f}", flush=True)
        student._seq_distill_reported = True
    return loss * warmup * 0.5 * len(img)


def loss(self, batch, preds=None):
    if METHOD not in ("selective-distill", "joint") or not self.training or not torch.is_grad_enabled():
        return ORIGINAL_LOSS(self, batch, preds)
    if preds is not None:
        raise RuntimeError("selective-distill expects the training model.loss(batch) call path")
    head = self.model[-1].fuse_detect
    handle = head.register_forward_pre_hook(capture)
    try:
        preds = self.forward(batch["img"])
        p3 = CAPTURE.pop(id(head))
    finally:
        handle.remove()
        CAPTURE.pop(id(head), None)
    det_loss, items = ORIGINAL_LOSS(self, batch, preds)
    distill = selected_distill(self, batch, p3)
    total = det_loss.clone()
    total.reshape(-1)[0] = total.reshape(-1)[0] + distill
    return total, items


def install(method):
    global METHOD
    METHOD = method
    DetectionModel.init_criterion = criterion
    DetectionModel.loss = loss
    print(f"[seq-v1] installed experiment-local method={method}; no architecture or export operators added", flush=True)
