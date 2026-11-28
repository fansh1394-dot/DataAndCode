"""Evaluate an experiment checkpoint with COCO box areas in original pixels."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

from PIL import Image
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def shift_thermal(thermal, dx, dy):
    """Translate the IR image without wraparound in resized input pixels."""
    if dx == dy == 0:
        return thermal
    height, width = thermal.shape[-2:]
    if abs(dx) >= width or abs(dy) >= height:
        raise ValueError("Thermal shift must be smaller than the model input")
    moved = torch.zeros_like(thermal)
    x0, x1 = max(0, -dx), min(width, width - dx)
    y0, y1 = max(0, -dy), min(height, height - dy)
    moved[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx] = thermal[..., y0:y1, x0:x1]
    return moved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--dataset", required=True, choices=("M3FD", "LLVIP"))
    p.add_argument("--data-root", type=Path, help="Dataset parent directory; defaults to ROOT/data")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batch-size", default=2, type=int)
    p.add_argument("--img-size", default=640, type=int,
                   help="Input long-side target; positive multiple of 32")
    p.add_argument("--export-details", action="store_true",
                   help="Write COCO annotations and predictions for paired error analysis")
    p.add_argument("--ir-shift", nargs=2, type=int, default=(0, 0),
                   metavar=("DX", "DY"), help="Synthetic translation of IR only, in resized input pixels")
    a = p.parse_args()
    if a.img_size < 32 or a.img_size % 32 or a.batch_size < 1:
        p.error("--img-size must be a positive multiple of 32 and --batch-size must be positive")
    root = a.root.resolve(strict=True)
    sys.path.insert(0, str(root / "source/RGB-T OD"))
    from models.experimental import attempt_load
    from utils.datasets import create_dataloader_rgb_ir
    from utils.general import non_max_suppression, scale_coords

    data = (a.data_root or root / "data").resolve(strict=True) / a.dataset
    config = yaml.safe_load((data / f"{a.dataset.lower()}_{a.split}.yaml").read_text())
    audit = json.loads((data / "audit.json").read_text())
    manifest_hash = hashlib.sha256((data / "manifest.jsonl").read_bytes()).hexdigest()
    if manifest_hash != audit["manifest_sha256"]:
        raise RuntimeError("Dataset manifest does not match the data audit")
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(config["names"])]
    images, gt, ids = [], [], {}
    label_dir = data / "labels" / a.split
    for image_id, image in enumerate(sorted(Path(config["val_rgb"]).iterdir()), 1):
        with Image.open(image) as decoded:
            width, height = decoded.size
        ids[image.stem] = image_id
        images.append({"id": image_id, "file_name": image.name, "width": width, "height": height})
        for line in (label_dir / f"{image.stem}.txt").read_text().splitlines():
            c, cx, cy, w, h = map(float, line.split())
            bw, bh = w * width, h * height
            x, y = (cx - w / 2) * width, (cy - h / 2) * height
            gt.append({"id": len(gt) + 1, "image_id": image_id, "category_id": int(c) + 1, "bbox": [x, y, bw, bh], "area": round(bw * bh, 3), "iscrowd": 0})

    device = torch.device("cuda:0")
    model = attempt_load(str(a.weights.resolve(strict=True)), map_location=device).half().eval()
    ds_opt = SimpleNamespace(single_cls=False, rect=True)
    dataloader, dataset = create_dataloader_rgb_ir(
        config["val_rgb"], config["val_ir"], a.img_size, a.batch_size, 32,
        ds_opt, pad=0.5, rect=True, workers=2,
    )
    if len(dataset) != len(images):
        raise RuntimeError(f"Evaluator loaded {len(dataset)} pairs but the manifest contains {len(images)}")
    if any(Path(v).stem != Path(t).stem for v, t in zip(dataset.img_files_rgb, dataset.img_files_ir)):
        raise RuntimeError("RGB and infrared loader order is not paired")
    detections, seen = [], set()
    with torch.inference_mode():
        for inputs, _, paths, shapes in dataloader:
            inputs = inputs.to(device, dtype=torch.float16) / 255
            raw = model(inputs[:, :3], shift_thermal(inputs[:, 3:], *a.ir_shift))[0]
            predictions = non_max_suppression(raw, 0.001, 0.5, multi_label=True)
            for path, prediction, shape in zip(paths, predictions, shapes):
                image_id = ids[Path(path).stem]
                seen.add(image_id)
                prediction = prediction.float()
                scale_coords(inputs.shape[2:], prediction[:, :4], shape[0], shape[1])
                for x1, y1, x2, y2, confidence, category in prediction.cpu().tolist():
                    if x2 > x1 and y2 > y1:
                        detections.append({"image_id": image_id, "category_id": int(category) + 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": confidence})
    if len(seen) != len(images):
        raise RuntimeError("Evaluation did not cover all pairs")
    reference = COCO()
    reference.dataset = {"info": {}, "images": images, "annotations": gt, "categories": categories}
    reference.createIndex()
    if detections:
        predicted = reference.loadRes(detections)
    else:
        predicted = COCO()
        predicted.dataset = {**reference.dataset, "annotations": []}
        predicted.createIndex()
    evaluator = COCOeval(reference, predicted, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    keys = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large")
    metrics = {k: None if float(v) < 0 else float(v) for k, v in zip(keys, evaluator.stats)}
    result = {"dataset": a.dataset, "split": a.split, "manifest_sha256": manifest_hash, "checkpoint": str(a.weights), "pairs": len(images), "ground_truth_boxes": len(gt), "predictions": len(detections), "metrics": metrics, "metric_unit": "fraction", "img_size": a.img_size, "conf_thres": 0.001, "nms_iou": 0.5, "area_units": "original image pixels", "batch_size": a.batch_size, "ir_shift_input_px": list(a.ir_shift)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.export_details:
        annotation_path = a.output.with_name(a.output.stem + "_annotations.json")
        prediction_path = a.output.with_name(a.output.stem + "_predictions.json")
        annotation_path.write_text(json.dumps(reference.dataset), encoding="utf-8")
        prediction_path.write_text(json.dumps(detections), encoding="utf-8")
        result["annotations_file"] = str(annotation_path)
        result["predictions_file"] = str(prediction_path)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
