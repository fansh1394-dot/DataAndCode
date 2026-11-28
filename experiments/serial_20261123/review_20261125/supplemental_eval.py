"""复用项目验证器补充 AP75、尺度召回和 ReliableFusion 错位评测；不训练、不改权重。"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJ = Path(os.environ.get("MM_PROJ", "/3250410011/root/rivermind-fs/DataAndCode/code/project"))
OUT = Path(os.environ["REVIEW_OUT"])
os.environ["MM_PROJ"] = str(PROJ)
os.chdir(PROJ)
sys.path.insert(0, str(PROJ))
torch.set_num_threads(4)

from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator
from ultralytics.utils.metrics import box_iou

ORIGINAL_UPDATE = DualHeadDetectionValidator._update_branch_metrics
ORIGINAL_CALL = DualHeadDetectionValidator.__call__
BINS = {"all": (0, float("inf")), "lt8": (0, 8), "8to16": (8, 16), "lt16": (0, 16), "16to32": (16, 32), "ge32": (32, float("inf"))}


def matched_gt(ious, threshold):
    """与项目默认 match_predictions 相同的 IoU 贪心一对一匹配。"""
    matches = np.array(np.nonzero(ious >= threshold)).T
    if len(matches) > 1:
        matches = matches[ious[matches[:, 0], matches[:, 1]].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
    return matches[:, 0] if len(matches) else np.array([], dtype=int)


def record_bucket_recall(self, name, preds, batch):
    ORIGINAL_UPDATE(self, name, preds, batch)
    if name != "fuse":
        return
    chosen, selected = self._select_valid_samples(batch, preds, "valid_rgb")
    if selected is None:
        return
    if not hasattr(self, "review_buckets"):
        self.review_buckets = {k: {"gt": 0, "hit_iou50_conf025": 0, "hit_iou75_conf025": 0} for k in BINS}
    for si, pred in enumerate(chosen):
        gt = self._prepare_batch(si, selected)
        predn = self._prepare_pred(pred, gt)
        boxes = gt["bboxes"]
        if not len(boxes):
            continue
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0)
        sides = torch.sqrt(wh[:, 0] * wh[:, 1]).cpu().numpy() * 640 / max(gt["ori_shape"])
        keep = predn["conf"] >= 0.25
        ious = box_iou(boxes, predn["bboxes"][keep])
        ious *= gt["cls"][:, None] == predn["cls"][keep][None, :]
        ious = ious.cpu().numpy()
        hits = {threshold: matched_gt(ious, threshold) for threshold in (0.5, 0.75)}
        for key, (lo, hi) in BINS.items():
            mask = (sides >= lo) & (sides < hi)
            stat = self.review_buckets[key]
            stat["gt"] += int(mask.sum())
            stat["hit_iou50_conf025"] += int(mask[hits[0.5]].sum())
            stat["hit_iou75_conf025"] += int(mask[hits[0.75]].sum())


def record_summary(self, *args, **kwargs):
    result = ORIGINAL_CALL(self, *args, **kwargs)
    result["review/AP75_fuse"] = float(self.branch_metrics["fuse"].box.map75)
    buckets = getattr(self, "review_buckets", {})
    for stat in buckets.values():
        for threshold in ("50", "75"):
            stat["recall_iou" + threshold + "_conf025"] = stat["hit_iou" + threshold + "_conf025"] / stat["gt"] if stat["gt"] else None
    bucket_file = OUT / (self.args.name + "_buckets.json")
    bucket_file.write_text(json.dumps({"branch": "fuse", "size_space": "equivalent_side_sqrt_wh_at_640", "conf": 0.25, "AP75_fuse": result["review/AP75_fuse"], "buckets": buckets}, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


DualHeadDetectionValidator._update_branch_metrics = record_bucket_recall
DualHeadDetectionValidator.__call__ = record_summary
spec = importlib.util.spec_from_file_location("review_eval_split", PROJ / "scripts/eval_split.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
OUT.mkdir(parents=True, exist_ok=True)
jobs = [(f"{base}_b16_s{seed}", "test", 0) for base in ("M0_fair", "ScaleAssign") for seed in range(3)]
jobs += [("ReliableFusion_150e_b16_s0", "test", 0)]
jobs += [("ReliableFusion_150e_b16_s0", "val", dx) for dx in (0, 2, 4, 6, 8)]
for name, split, dx in jobs:
    tag = f"review_{name}_{split}_dx{dx}"
    if (OUT / (tag + ".json")).exists() and (OUT / (tag + "_buckets.json")).exists():
        continue
    print("REVIEW_START", tag, flush=True)
    sys.argv = ["eval_split.py", "--weights", str(PROJ / "YOLO26/ResTest" / name / "weights/best.pt"), "--data", "/root/rivermind-fs/mendeley_split/data.yaml", "--split", split, "--labels-mode", "dual", "--imgsz", "640", "--batch", "16", "--workers", "4", "--device", "0", "--tag", tag, "--out", str(OUT / (tag + ".json"))]
    if dx:
        sys.argv += ["--ir-shift", f"{dx},0"]
    entry.main()
    print("REVIEW_DONE", tag, flush=True)
    torch.cuda.empty_cache()
