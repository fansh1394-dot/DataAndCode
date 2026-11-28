#!/usr/bin/env python3
"""Run the native multimodal evaluator and compute fixed native-pixel size buckets."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
PROJECT = REPO / "code/project"
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(PROJECT))
os.environ["MM_PROJ"] = str(PROJECT)

import numpy as np
from PIL import Image
import torch
import yaml

from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator
from ultralytics.utils.metrics import ap_per_class, box_iou, compute_ap

BOUNDS = {"all": (0, np.inf), "lt16": (0, 16), "b16_32": (16, 32),
          "b32_64": (32, 64), "gt64": (64, np.inf)}


def bucket_statistics(data_path, split, native_stats_path):
    config = yaml.safe_load(Path(data_path).read_text())
    root = Path(config["path"])
    native_rows = [json.loads(line) for line in Path(native_stats_path).read_text().splitlines()]
    native_by_name = {}
    native_order = []
    for row in native_rows:
        name = Path(row["im_file"]).stem
        if name in native_by_name:
            raise RuntimeError("Duplicate native statistics frame: " + name)
        native_by_name[name] = row
        native_order.append(name)
    frame_records = {}
    thresholds = torch.linspace(0.5, 0.95, 10).numpy()
    totals = {key: 0 for key in BOUNDS}
    negative_frames = negative_predictions = 0
    for image in sorted((root / "images" / split).glob("*.png")):
        width, height = Image.open(image).size
        rows = (root / "labels" / split / (image.stem + ".txt")).read_text().splitlines()
        labels = np.array([list(map(float, x.split())) for x in rows], dtype=np.float32).reshape(-1, 5)
        if len(labels) and np.any(labels[:, 0] != 0):
            raise ValueError("This bucket protocol expects the single UAV class.")
        xywh = labels[:, 1:] * np.array([width, height, width, height], dtype=np.float32)
        if image.stem not in native_by_name:
            raise RuntimeError("Native statistics omitted frame: " + image.stem)
        item = native_by_name[image.stem]
        gt = np.array(item["gt_boxes"], dtype=np.float32).reshape(-1, 4)
        gt_side = np.sqrt(np.maximum(gt[:, 2:] - gt[:, :2], 0).prod(1))
        boxes = np.array(item["bboxes"], dtype=np.float32).reshape(-1, 4)
        scores = np.array(item["conf"], dtype=np.float32)
        classes = np.array(item["cls"], dtype=np.float32)
        if len(boxes) != len(scores) or len(classes) != len(scores):
            raise RuntimeError("Invalid prediction lengths: " + image.stem)
        pred_side = np.sqrt(np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1))
        overlap = box_iou(torch.from_numpy(gt), torch.from_numpy(boxes)).numpy()
        overlap[:, classes != 0] = 0
        matches = np.full((len(boxes), 10), -1, dtype=int)
        for index, threshold in enumerate(thresholds):
            pairs = np.array(np.nonzero(overlap >= threshold)).T
            if len(pairs) > 1:
                pairs = pairs[overlap[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
                pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
                pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
            if len(pairs):
                matches[pairs[:, 1], index] = pairs[:, 0]
        if len(gt) == 0:
            negative_frames += 1
            negative_predictions += int((scores >= .25).sum())
        for key, (low, high) in BOUNDS.items():
            member = (gt_side >= low) & (gt_side < high)
            totals[key] += int(member.sum())
            tp = np.zeros(matches.shape, dtype=bool)
            include = np.zeros(matches.shape, dtype=bool)
            for index in range(10):
                matched = matches[:, index] >= 0
                if matched.any():
                    tp[matched, index] = member[matches[matched, index]]
                include[:, index] = tp[:, index] | (
                    ~matched & (pred_side >= low) & (pred_side < high)
                )
            frame_records.setdefault(image.stem, []).append((key, scores, tp, include))
    prediction_names = set(native_order)
    ordered_images = native_order + [name for name in frame_records if name not in prediction_names]
    records = [entry for name in ordered_images for entry in frame_records[name]]
    result = {}
    for key in BOUNDS:
        selected = [x for x in records if x[0] == key]
        scores = np.concatenate([x[1] for x in selected])
        tp = np.concatenate([x[2] for x in selected])
        include = np.concatenate([x[3] for x in selected])
        order = np.argsort(-scores)
        average_precision = []
        for index in range(10):
            keep = order[include[order, index]]
            success = tp[keep, index].astype(float)
            cumulative_tp = success.cumsum()
            cumulative_fp = (1 - success).cumsum()
            recall = cumulative_tp / max(totals[key], 1)
            precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
            average_precision.append(float(compute_ap(recall, precision)[0]) if len(keep) else 0.0)
        at25 = (scores >= .25) & include[:, 0]
        tp25 = int((tp[:, 0] & at25).sum())
        fp25 = int((~tp[:, 0] & at25).sum())
        result[key] = {
            "nGT": totals[key], "AP50-95": float(np.mean(average_precision)),
            "AP50": average_precision[0], "AP75": average_precision[5],
            "recall@0.25": tp25 / max(totals[key], 1),
            "precision@0.25": tp25 / max(tp25 + fp25, 1), "TP50": tp25, "FP50": fp25,
        }
    raw_tp = np.concatenate([np.asarray(row["tp"], dtype=bool).reshape(-1, 10) for row in native_rows])
    raw_conf = np.concatenate([np.asarray(row["conf"], dtype=np.float32) for row in native_rows])
    raw_cls = np.concatenate([np.asarray(row["cls"], dtype=np.float32) for row in native_rows])
    raw_targets = np.concatenate([np.asarray(row["target_cls"], dtype=np.float32) for row in native_rows])
    native_ap = ap_per_class(raw_tp, raw_conf, raw_cls, raw_targets, plot=False)[5]
    result["all"]["AP50-95"] = float(native_ap.mean()) if native_ap.size else 0.0
    result["all"]["AP50"] = float(native_ap[:, 0].mean()) if native_ap.size else 0.0
    result["all"]["AP75"] = float(native_ap[:, 5].mean()) if native_ap.size else 0.0
    return {"head": "fuse", "buckets": result, "background_frames": negative_frames,
            "background_FP@0.25": negative_predictions,
            "size_definition": "sqrt(GT width*height) in original image pixels, fixed across inference sizes",
            "matching": "native greedy all-GT IoU matching; other-bucket matches ignored; unmatched predictions area-filtered"}


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--bucket-out", required=True)
    options, rest = parser.parse_known_args()
    def value(flag, default=None):
        return rest[rest.index(flag) + 1] if flag in rest else default
    dump_path = value("--dump-preds")
    native_stats_path = value("--dump-native-stats")
    if not dump_path or not native_stats_path:
        raise ValueError("--dump-preds and --dump-native-stats are required for bucket evaluation.")
    Path(native_stats_path).parent.mkdir(parents=True, exist_ok=True)
    Path(native_stats_path).write_text("", encoding="utf-8")
    original_init = DualHeadDetectionValidator.__init__
    original_update = DualHeadDetectionValidator.update_metrics
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.args.save_json = True
    def capture_native_stats(self, preds, batch):
        if not self.args.save_json:
            return original_update(self, preds, batch)
        first = len(self.metrics.stats["conf"])
        prepared = []
        for index, pred in enumerate(preds):
            pbatch = self._prepare_batch(index, batch)
            predn = self._prepare_pred(pred, pbatch)
            prepared.append({
                "im_file": str(batch["im_file"][index]),
                "gt_boxes": pbatch["bboxes"].detach().cpu().tolist(),
                "bboxes": predn["bboxes"].detach().cpu().tolist(),
            })
        original_update(self, preds, batch)
        output = Path(native_stats_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as stream:
            for index, row in enumerate(prepared):
                stat_index = first + index
                row["conf"] = self.metrics.stats["conf"][stat_index].tolist()
                row["cls"] = self.metrics.stats["pred_cls"][stat_index].tolist()
                row["target_cls"] = self.metrics.stats["target_cls"][stat_index].tolist()
                row["tp"] = self.metrics.stats["tp"][stat_index].astype(int).tolist()
                stream.write(json.dumps(row) + "\n")
    DualHeadDetectionValidator.__init__ = initialize
    DualHeadDetectionValidator.update_metrics = capture_native_stats
    import scripts.eval_split as native
    native_args = []
    skip_value = False
    for argument in rest:
        if skip_value:
            skip_value = False
            continue
        if argument == "--dump-native-stats":
            skip_value = True
            continue
        native_args.append(argument)
    sys.argv = [str(PROJECT / "scripts/eval_split.py")] + native_args
    status = native.main()
    if status:
        return status
    payload = bucket_statistics(value("--data"), value("--split", "test"), native_stats_path)
    metrics_file = Path(value("--out"))
    native_metrics = json.loads(metrics_file.read_text())["metrics"]
    native_ap = native_metrics["metrics/fuse/metrics/mAP50-95(B)"]
    payload["overall_native_mAP50-95"] = native_ap
    payload["overall_AP_difference"] = payload["buckets"]["all"]["AP50-95"] - native_ap
    if abs(payload["overall_AP_difference"]) > .005:
        raise RuntimeError("Native and dumped-prediction overall AP mismatch: " + str(payload["overall_AP_difference"]))
    Path(options.bucket_out).write_text(json.dumps(payload, indent=2) + "\n")
    print("[Bucket evaluation]", json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
