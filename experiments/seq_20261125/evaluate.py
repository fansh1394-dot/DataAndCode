"""同项目验证器评测；增加 COCO 尺度 ignore AP、定位诊断及二维错位/旋转。"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJ = Path(os.environ["MM_PROJ"])
sys.path.insert(0, str(PROJ))
from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator
from ultralytics.utils.metrics import box_iou

ORIGINAL_UPDATE = DualHeadDetectionValidator._update_branch_metrics
ORIGINAL_CALL = DualHeadDetectionValidator.__call__
RECORDS = []
CONDITION = {}
OUTPUT = None


def json_write(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def update(self, name, preds, batch):
    ORIGINAL_UPDATE(self, name, preds, batch)
    if name != "fuse":
        return
    chosen, selected = self._select_valid_samples(batch, preds, "valid_rgb")
    if selected is None:
        return
    for si, pred in enumerate(chosen):
        gt = self._prepare_batch(si, selected)
        pn = self._prepare_pred(pred, gt)
        scale = 640 / max(gt["ori_shape"])
        h, w = gt["ori_shape"]
        RECORDS.append({"file": str(selected["im_file"][si]), "shape640": [h * scale, w * scale],
                        "gt": (gt["bboxes"] * scale).cpu().tolist(), "gt_cls": gt["cls"].cpu().tolist(),
                        "pred": (pn["bboxes"] * scale).cpu().tolist(), "conf": pn["conf"].cpu().tolist(),
                        "pred_cls": pn["cls"].cpu().tolist()})


def coco_summary(records):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "UAV"}], "info": {}}
    detections = []
    for img_id, r in enumerate(records):
        gt["images"].append({"id": img_id})
        for box, cls in zip(r["gt"], r["gt_cls"]):
            x1, y1, x2, y2 = box
            wh = [max(0, x2 - x1), max(0, y2 - y1)]
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": img_id,
                                      "category_id": int(cls), "bbox": [x1, y1, *wh],
                                      "area": wh[0] * wh[1], "iscrowd": 0})
        for box, cls, conf in zip(r["pred"], r["pred_cls"], r["conf"]):
            x1, y1, x2, y2 = box
            detections.append({"image_id": img_id, "category_id": int(cls), "bbox": [x1, y1, max(0, x2 - x1), max(0, y2 - y1)], "score": conf})
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        if detections:
            dt = coco.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {**gt, "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(coco, dt, "bbox")
        evaluator.params.maxDets = [300]
        evaluator.params.areaRngLbl = ["all", "lt8", "8to16", "lt16", "16to32", "ge32"]
        below = lambda x: float(np.nextafter(float(x), -np.inf))
        evaluator.params.areaRng = [[0, 1e10], [0, below(64)], [64, below(256)], [0, below(256)], [256, below(1024)], [1024, 1e10]]
        evaluator.evaluate()
        evaluator.accumulate()
    p = evaluator.eval["precision"]
    out = {}
    for index, label in enumerate(evaluator.params.areaRngLbl):
        arr = p[:, :, :, index, 0]
        at50, at75 = arr[0], arr[5]
        mean = lambda a: float(a[a >= 0].mean()) if (a >= 0).any() else None
        out[label] = {"AP50_95": mean(arr), "AP50": mean(at50), "AP75": mean(at75)}
    return out


def localization(records):
    bins = {"all": (0, np.inf), "lt8": (0, 8), "8to16": (8, 16), "lt16": (0, 16), "16to32": (16, 32), "ge32": (32, np.inf)}
    out = {k: {"gt": 0, "hit50": 0, "hit75": 0, "loose_matches": 0, "center_error_over_side": [], "abs_log_wh_error": []} for k in bins}
    rho = {k: {"gt": 0, "hit50": 0, "hit75": 0} for k in ["0to025", "025to05", "05to1", "ge1"]}
    cross = {}
    fp = 0
    for r in records:
        g = np.asarray(r["gt"], dtype=float).reshape(-1, 4)
        pr = np.asarray(r["pred"], dtype=float).reshape(-1, 4)
        keep = np.asarray(r["conf"]) >= 0.25
        pr = pr[keep]
        classes = np.asarray(r["pred_cls"])[keep]
        gclasses = np.asarray(r["gt_cls"])
        if len(g) and len(pr):
            iou = box_iou(torch.tensor(g), torch.tensor(pr)).numpy()
            iou *= gclasses[:, None] == classes[None, :]
        else:
            iou = np.zeros((len(g), len(pr)))
        matches = {}
        for threshold in (0.1, 0.5, 0.75):
            ij = np.array(np.nonzero(iou >= threshold)).T
            if len(ij):
                ij = ij[iou[ij[:, 0], ij[:, 1]].argsort()[::-1]]
                ij = ij[np.unique(ij[:, 1], return_index=True)[1]]
                ij = ij[np.unique(ij[:, 0], return_index=True)[1]]
            matches[threshold] = {int(i): int(j) for i, j in ij}
        fp += len(pr) - len(matches[0.5])
        for gi, box in enumerate(g):
            wh = np.maximum(box[2:] - box[:2], 1e-8)
            side = float(np.sqrt(wh.prod()))
            for name, (lo, hi) in bins.items():
                if not lo <= side < hi:
                    continue
                z = out[name]
                z["gt"] += 1
                z["hit50"] += gi in matches[0.5]
                z["hit75"] += gi in matches[0.75]
                if gi in matches[0.1]:
                    pred = pr[matches[0.1][gi]]
                    z["loose_matches"] += 1
                    z["center_error_over_side"].append(float(np.linalg.norm((pred[:2] + pred[2:] - box[:2] - box[2:]) / 2) / side))
                    z["abs_log_wh_error"].append(float(np.abs(np.log(np.maximum(pred[2:] - pred[:2], 1e-8) / wh)).mean()))
            theta = np.deg2rad(CONDITION["rotate"])
            center = (box[:2] + box[2:]) / 2 - np.array(r["shape640"])[::-1] / 2
            moved = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]) @ center
            delta = moved - center + [CONDITION["dx"], CONDITION["dy"]]
            ratio = np.linalg.norm(delta) / side
            label = "0to025" if ratio < 0.25 else "025to05" if ratio < 0.5 else "05to1" if ratio < 1 else "ge1"
            z = rho[label]
            z["gt"] += 1
            z["hit50"] += gi in matches[0.5]
            z["hit75"] += gi in matches[0.75]
            size_label = "lt8" if side < 8 else "8to16" if side < 16 else "16to32" if side < 32 else "ge32"
            z = cross.setdefault(label + "/" + size_label, {"gt": 0, "hit50": 0, "hit75": 0})
            z["gt"] += 1
            z["hit50"] += gi in matches[0.5]
            z["hit75"] += gi in matches[0.75]
    for stat in out.values():
        for name in ("center_error_over_side", "abs_log_wh_error"):
            values = stat.pop(name)
            stat[name + "_median"] = float(np.median(values)) if values else None
        for v in ("50", "75"):
            stat["R" + v + "_conf025"] = stat["hit" + v] / stat["gt"] if stat["gt"] else None
    return {"size": out, "rho": rho, "rho_by_size": cross, "false_positives_conf025_iou05": fp, "conf": 0.25}


def call(self, *args, **kwargs):
    ret = ORIGINAL_CALL(self, *args, **kwargs)
    extra = {"native_ultralytics": ret, "AP75_fuse": float(self.branch_metrics["fuse"].box.map75),
             "coco_area": coco_summary(RECORDS), "localization": localization(RECORDS),
             "condition": CONDITION, "images": len(RECORDS), "size_space": "sqrt_wh_at640", "max_det": 300}
    json_write(OUTPUT, extra)
    if not CONDITION["dx"] and not CONDITION["dy"] and not CONDITION["rotate"]:
        with gzip.open(OUTPUT.with_suffix(".predictions.json.gz"), "wt", encoding="utf-8") as f:
            json.dump(RECORDS, f, ensure_ascii=False)
    return ret


def main():
    global CONDITION, OUTPUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--mode", choices=("clean", "robust"), default="clean")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    outdir = run / "eval" / args.name / args.split
    outdir.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("seq_eval_split", PROJ / "scripts/eval_split.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    DualHeadDetectionValidator._update_branch_metrics = update
    DualHeadDetectionValidator.__call__ = call
    conditions = [("clean", 0, 0, 0)]
    if args.mode == "robust":
        for axis in ("x", "y"):
            for amount in (2, 4, 6, 8):
                for sign in (-1, 1):
                    value = amount * sign
                    conditions.append((f"{axis}{value:+d}", value if axis == "x" else 0, value if axis == "y" else 0, 0))
        for rotate in (-2, -1, 1, 2):
            conditions.append((f"rot{rotate:+d}", 0, 0, rotate))
    for label, dx, dy, rotate in conditions:
        tag = f"{args.name}_{args.split}_{label}_{args.imgsz}"
        OUTPUT = outdir / (label + f"_{args.imgsz}_detail.json")
        if OUTPUT.exists():
            continue
        RECORDS.clear()
        CONDITION = {"dx": dx, "dy": dy, "rotate": rotate, "input_size": args.imgsz}
        sys.argv = ["eval_split.py", "--weights", str(PROJ / "YOLO26/ResTest" / args.name / "weights/best.pt"),
                    "--data", "/root/rivermind-fs/mendeley_seq_v1/data.yaml", "--split", args.split,
                    "--labels-mode", "dual", "--imgsz", str(args.imgsz), "--batch", "16", "--workers", "4", "--device", "0",
                    "--tag", tag, "--out", str(outdir / (label + f"_{args.imgsz}.json"))]
        if dx or dy:
            sys.argv += [f"--ir-shift={dx},{dy}"]
        if rotate:
            sys.argv += ["--ir-rotate", str(rotate)]
        with torch.inference_mode():
            entry.main()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
