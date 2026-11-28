#!/usr/bin/env python3
"""Controlled 640-pixel small-target experiments on shared 800-pixel augmented views."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
PROJECT = REPO / "code/project"
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(PROJECT))

import torch
import torch.nn.functional as F

from ultralytics import YOLOMM
import ultralytics.models.yolo.multimodal as multimodal
from ultralytics.models.yolo.multimodal.train import MultiModalDetectionTrainer
from ultralytics.nn.mm.distill.losses import compute_masked_smooth_l1
from ultralytics.utils import LOGGER
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import TaskAlignedAssigner
from ultralytics.utils.torch_utils import de_parallel

MODE = "control"
TEACHER_WEIGHTS = REPO / "results/yolo26_restest/mdp150_M0_concat_s0/weights/best.pt"
ORIGINAL_METRICS = TaskAlignedAssigner.get_box_metrics
ORIGINAL_ASSIGN = TaskAlignedAssigner.forward


def scale_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt):
    original_metric, overlaps = ORIGINAL_METRICS(
        self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt
    )
    if not getattr(self, "_small_scale_enabled", False):
        return original_metric, overlaps
    valid = mask_gt.bool()
    count = pd_bboxes.shape[1]
    gt = gt_bboxes.unsqueeze(2).expand(-1, -1, count, -1)[valid]
    pd = pd_bboxes.unsqueeze(1).expand(-1, gt_bboxes.shape[1], -1, -1)[valid]
    gt_wh = (gt[:, 2:] - gt[:, :2]).clamp_min(0)
    small = gt_wh.prod(-1).sqrt() < self._small_side
    center_error = ((gt[:, :2] + gt[:, 2:] - pd[:, :2] - pd[:, 2:]) / 2).square().sum(-1)
    shape_error = (gt_wh - (pd[:, 2:] - pd[:, :2])).square().sum(-1) / 4
    nwd = torch.exp(-(center_error + shape_error).clamp_min(0).sqrt() / self._small_side)
    similarity = overlaps.clone()
    similarity[valid] = torch.where(small, 0.75 * overlaps[valid] + 0.25 * nwd, overlaps[valid])
    classes = gt_labels.long().squeeze(-1).clamp(0, pd_scores.shape[-1] - 1)
    scores = pd_scores.permute(0, 2, 1).gather(
        1, classes.unsqueeze(-1).expand(-1, -1, count)
    )
    metric = scores.pow(self.alpha) * similarity.pow(self.beta)
    metric = torch.where(valid, metric, torch.zeros_like(metric))
    # Keep native CIoU for target-score normalization and conflict resolution.
    return metric, overlaps


@torch.no_grad()
def record_assignment(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
    result = ORIGINAL_ASSIGN(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
    if getattr(self, "_small_record", False):
        wh = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).clamp_min(0)
        tiny = (wh.prod(-1).sqrt() < self._small_side) & mask_gt.squeeze(-1).bool()
        target_index, foreground = result[4].long(), result[3].bool()
        tiny_positive = tiny.gather(1, target_index) & foreground if tiny.shape[1] else foreground
        self._small_last = (int(tiny.sum()), int(tiny_positive.sum()), int(foreground.sum()))
    return result


TaskAlignedAssigner.get_box_metrics = scale_metrics
TaskAlignedAssigner.forward = record_assignment


def reliable_mask(batch, predictions, feature_shape, side):
    """Select small GT neighborhoods whose teacher box has matching class and IoU."""
    batch_size, _, height, width = feature_shape
    device = predictions.device
    mask = predictions.new_zeros((batch_size, 1, height, width))
    boxes = batch["bboxes"].to(device)
    indices = batch["batch_idx"].to(device).long().view(-1)
    classes = batch["cls"].to(device).long().view(-1)
    student_h, student_w = batch["img"].shape[-2:]
    image_scale = boxes.new_tensor([student_w, student_h, student_w, student_h])
    pixel_boxes = xywh2xyxy(boxes * image_scale)
    small = ((boxes[:, 2] * student_w * boxes[:, 3] * student_h).sqrt() < side)
    accepted = 0
    for b in range(batch_size):
        selected = (indices == b) & small
        gt, cls = pixel_boxes[selected], classes[selected]
        pd = predictions[b]
        pd = pd[pd[:, 4] >= 0.25]
        if gt.numel() == 0 or pd.numel() == 0:
            continue
        iou = box_iou(gt, pd[:, :4])
        iou = iou.masked_fill(cls[:, None] != pd[:, 5].long()[None, :], -1)
        best_iou = iou.max(1).values
        gt = gt[best_iou >= 0.5]
        accepted += len(gt)
        for target in gt:
            center = (target[:2] + target[2:]) / 2
            half = (target[2:] - target[:2]) * 0.75
            low = ((center - half) / image_scale[:2] * target.new_tensor([width, height])).floor().long()
            high = ((center + half) / image_scale[:2] * target.new_tensor([width, height])).ceil().long()
            low = torch.maximum(low, low.new_zeros(2))
            high = torch.minimum(high, high.new_tensor([width, height]))
            high = torch.maximum(high, low + 1)
            mask[b, 0, low[1]:high[1], low[0]:high[0]] = 1
    return mask, accepted, int(small.sum())


class SmallTargetTrainer(MultiModalDetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train":
            return super().build_dataset(img_path, mode, batch)
        original = self.args
        self.args = copy.copy(original)
        self.args.imgsz = int(self.args.imgsz * 1.25)
        try:
            dataset = super().build_dataset(img_path, mode, batch)
        finally:
            self.args = original
        return dataset

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        if world_size > 1 or self.distill_runtime is not None:
            raise ValueError("This experiment entry uses one device and its own selective feature KD.")
        self.small_mode = MODE
        self.small_side = 16 * self.args.imgsz / 640
        self.small_stats = {"batches": 0, "kd": 0.0, "mask": 0, "accepted": 0, "tiny_gt": 0,
                            "tiny_positive": 0, "positive": 0}
        student = de_parallel(self.model)
        student.criterion = student.init_criterion()
        for key in ("branch_criteria", "branch_criteria_o2o"):
            criteria = getattr(student.criterion, key)
            for name in ("fuse", "fuse_ir"):
                assigner = criteria[name].assigner
                assigner._small_scale_enabled = MODE in ("assign", "joint")
                assigner._small_record = name == "fuse" and key == "branch_criteria_o2o"
                assigner._small_side = self.small_side
        if self.start_epoch:
            student.criterion.updates = self.start_epoch - 1
            student.criterion.update()
        self.teacher = None
        if MODE in ("distill", "joint"):
            self.teacher = YOLOMM(str(TEACHER_WEIGHTS)).model.float().to(self.device).eval()
            self.teacher.requires_grad_(False)
            self.teacher.criterion = None
        protocol = {
            "mode": MODE, "student_size": self.args.imgsz,
            "training_augmented_view_size": int(self.args.imgsz * 1.25),
            "teacher_size": int(self.args.imgsz * 1.25), "teacher_weights": str(TEACHER_WEIGHTS),
            "teacher_input": "source images augmented at 800, before student downsampling",
            "feature_layer": 48, "mask": "small GT neighborhood 1.5x, class match, confidence>=0.25, IoU>=0.5",
            "kd_weight": 0.25, "kd_warmup_epochs": 10,
            "assignment": "fuse/fuse_ir only; 0.75*CIoU+0.25*NWD ranking for side<16; native regression",
            "batch": self.args.batch, "seed": self.args.seed
        }
        (self.save_dir / "small_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        LOGGER.info("[SmallTarget] " + json.dumps(protocol))

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        original = batch["img"]
        expected = int(self.args.imgsz * 1.25)
        if original.shape[-2:] != (expected, expected):
            raise RuntimeError(f"Expected common augmented view {expected}, got {original.shape}")
        if self.teacher is not None:
            batch["teacher_img"] = original
        batch["img"] = F.interpolate(original, size=(self.args.imgsz, self.args.imgsz),
                                     mode="bilinear", align_corners=False)
        return batch

    @torch.no_grad()
    def teacher_forward(self, images):
        features = []
        predictions = []
        captured = {}
        hook = self.teacher.model[48].register_forward_hook(
            lambda module, inputs, output: captured.update(feature=output.detach())
        )
        try:
            for part in images.split(4):
                output = self.teacher.predict(part)
                pred = output["fuse"][0]
                if pred.ndim != 3 or pred.shape[-1] != 6:
                    raise RuntimeError("Expected YOLO26 end-to-end xyxy/conf/class predictions.")
                features.append(captured.pop("feature"))
                predictions.append(pred)
        finally:
            hook.remove()
        return torch.cat(features), torch.cat(predictions)

    def compute_batch_loss(self, batch):
        student = de_parallel(self.model)
        assignment_stats = student.criterion.branch_criteria_o2o["fuse"].assigner
        assignment_stats._small_last = (0, 0, 0)
        teacher_feature = teacher_predictions = None
        if self.teacher is not None:
            teacher_feature, teacher_predictions = self.teacher_forward(batch.pop("teacher_img"))
            teacher_predictions = teacher_predictions.clone()
            teacher_predictions[..., :4] *= self.args.imgsz / (self.args.imgsz * 1.25)
        captured = {}
        hook = student.model[48].register_forward_hook(
            lambda module, inputs, output: captured.update(feature=output)
        ) if self.teacher is not None else None
        try:
            det_loss, items = super().compute_batch_loss(batch)
        finally:
            if hook is not None:
                hook.remove()
        kd = det_loss.new_zeros(())
        mask_pixels = accepted = tiny_gt = 0
        if self.teacher is not None:
            feature = captured["feature"]
            teacher_feature = F.interpolate(teacher_feature, size=feature.shape[-2:],
                                            mode="bilinear", align_corners=False)
            mask, accepted, tiny_gt = reliable_mask(batch, teacher_predictions, feature.shape, self.small_side)
            kd = compute_masked_smooth_l1(feature, teacher_feature, mask)
            mask_pixels = int(mask.sum())
            factor = 0.25 * min((self.epoch + 1) / 10, 1)
            det_loss = det_loss.sum() + factor * kd * batch["img"].shape[0]
        assignment = assignment_stats._small_last
        self.small_stats["batches"] += 1
        self.small_stats["kd"] += float(kd.detach())
        self.small_stats["mask"] += mask_pixels
        self.small_stats["accepted"] += accepted
        self.small_stats["tiny_gt"] += tiny_gt if self.teacher else assignment[0]
        self.small_stats["tiny_positive"] += assignment[1]
        self.small_stats["positive"] += assignment[2]
        return det_loss, items

    def save_metrics(self, metrics):
        count = max(self.small_stats["batches"], 1)
        values = {f"train/small_{key}": round(value / count, 6)
                  for key, value in self.small_stats.items() if key != "batches"}
        LOGGER.info("[SmallTarget] " + json.dumps(values))
        metrics.update(values)
        super().save_metrics(metrics)
        for key in self.small_stats:
            self.small_stats[key] = 0


def main():
    global MODE
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--small-mode", required=True, choices=("control", "assign", "distill", "joint"))
    parser.add_argument("--smoke-data", default=None)
    options, rest = parser.parse_known_args()
    MODE = options.small_mode
    torch.set_num_threads(4)
    multimodal.MultiModalDetectionTrainer = SmallTargetTrainer
    if options.smoke_data:
        old_train = YOLOMM.train
        def smoke_train(self, **kwargs):
            kwargs.update(fraction=1.0, close_mosaic=0, plots=False, optimizer="SGD")
            return old_train(self, **kwargs)
        YOLOMM.train = smoke_train
    sys.argv = [str(PROJECT / "train_v26.py")] + rest
    import train_v26
    return train_v26.main()


if __name__ == "__main__":
    raise SystemExit(main())
