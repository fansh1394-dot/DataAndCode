"""Audit persistent failures and GT-assisted diagnostic interventions, using saved predictions only."""

import argparse
from collections import Counter, defaultdict
import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from analyze_checkpoint_errors import diagnose_image, iou, size_bin


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(gt, predictions):
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO()
        c.dataset = gt
        c.createIndex()
        p = c.loadRes(predictions)
        e = COCOeval(c, p, "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    return dict(zip(("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"), map(float, e.stats)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    runs = a.root / "runs/M3FD"
    metadata = {r["id"]: r for r in map(json.loads, (a.root / "data_clean/M3FD/manifest.jsonl").read_text().splitlines())}
    gt_rows, fp_rows, scenarios, state_maps, axis_rows = [], [], {}, {}, []
    for mode in ("stock", "match"):
        for ck in ("best", "last"):
            run = runs / f"{mode}_seed3407_clean_60e_b2"
            gt = json.loads((run / f"coco_val_{ck}_annotations.json").read_text())
            preds = json.loads((run / f"coco_val_{ck}_predictions.json").read_text())
            names = {c["id"]: c["name"] for c in gt["categories"]}
            images = {im["id"]: im for im in gt["images"]}
            by_im, pred_by_im = defaultdict(list), defaultdict(list)
            for g in gt["annotations"]:
                by_im[g["image_id"]].append(g)
            for d in preds:
                pred_by_im[d["image_id"]].append(d)
            states = {}
            corrected_scores, corrected_boxes, removed_background = [], [], []
            for image_id, image in images.items():
                objects = by_im[image_id]
                predictions = pred_by_im[image_id]
                found, fp = diagnose_image(objects, predictions, .25)
                states.update(found)
                stem = Path(image["file_name"]).stem
                scale = 640 / max(image["width"], image["height"])
                for f in fp:
                    fp_rows.append({"model": mode, "checkpoint": ck, "image": image["file_name"], "proxy_group": metadata[stem]["proxy_group"],
                        "class": names[f["category_id"]], "error": f["error"], "score": f["score"],
                        "bbox": json.dumps(f["bbox"]), "area": size_bin(f["bbox"][2] * f["bbox"][3])})
                for g in objects:
                    same = [(iou(g["bbox"], d["bbox"]), d) for d in predictions if d["category_id"] == g["category_id"]]
                    value, best = max(same, key=lambda t: t[0], default=(0.0, None))
                    high = max((v for v, d in same if d["score"] >= .25), default=0)
                    score50 = max((d["score"] for v, d in same if v >= .5), default=0)
                    x, y, w, h = g["bbox"]
                    cx_error = cy_error = wr = hr = None
                    if best:
                        bx, by, bw, bh = best["bbox"]
                        cx_error = abs(bx + bw / 2 - x - w / 2) / w
                        cy_error = abs(by + bh / 2 - y - h / 2) / h
                        wr, hr = bw / w, bh / h
                        if mode == "stock" and .1 <= value < .5:
                            corrected = {"fix_center_x": [x+w/2-bw/2, by, bw, bh],
                                "fix_center_y": [bx, y+h/2-bh/2, bw, bh],
                                "fix_width": [bx+bw/2-w/2, by, w, bh],
                                "fix_height": [bx, by+bh/2-h/2, bw, h],
                                "fix_x_and_width": [x, by, w, bh], "fix_y_and_height": [bx, y, bw, h]}
                            axis_rows.append({"checkpoint": ck, "class_name": names[g["category_id"]],
                                "annotation_id": g["id"], "original_iou": value,
                                **{k: iou(g["bbox"], box) for k, box in corrected.items()}})
                    gt_rows.append({"model": mode, "checkpoint": ck, "annotation_id": g["id"], "image": image["file_name"],
                        "proxy_group": metadata[stem]["proxy_group"], "class": names[g["category_id"]], "area": size_bin(g["area"]),
                        "input_min_side": min(w, h) * scale, "input_width": w * scale, "input_height": h * scale,
                        "status": found[g["id"]]["status"], "best_candidate_iou": value, "best_iou_score": best["score"] if best else 0,
                        "best_high_score_iou": high, "max_iou50_score": score50, "center_dx_over_width": cx_error,
                        "center_dy_over_height": cy_error, "pred_gt_width_ratio": wr, "pred_gt_height_ratio": hr})
                for d in predictions:
                    same = [(iou(g["bbox"], d["bbox"]), g) for g in objects if g["category_id"] == d["category_id"]]
                    quality, nearest = max(same, key=lambda t: t[0], default=(0.0, None))
                    max_any = max((iou(g["bbox"], d["bbox"]) for g in objects), default=0)
                    # Diagnostic GT-assisted rescoring: preserve boxes/classes; no trainable method claimed.
                    corrected_scores.append({**d, "score": quality + 1e-4 * d["score"]})
                    corrected_boxes.append({**d, "bbox": nearest["bbox"]} if nearest and .1 <= quality < .5 else d)
                    if max_any >= .1:
                        removed_background.append(d)
            key = f"{mode}_{ck}"
            state_maps[key] = states
            scenarios[key] = {"recorded": json.loads((run / f"coco_val_{ck}.json").read_text())["metrics"]}
            for name, predictions in (("gt_iou_rescore", corrected_scores), ("gt_correct_poor_boxes", corrected_boxes), ("gt_remove_background", removed_background)):
                scenarios[key][name] = evaluate(gt, predictions)
            print(key, json.dumps(scenarios[key]), flush=True)
    save_csv(a.output / "gt_failure_inventory.csv", gt_rows)
    save_csv(a.output / "fp_inventory.csv", fp_rows)
    save_csv(a.output / "gt_axis_correction_diagnostic.csv", axis_rows)
    bins = []
    for mode in ("stock", "match"):
        for ck in ("best", "last"):
            rows = [r for r in gt_rows if r["model"] == mode and r["checkpoint"] == ck]
            for cls in ("People", "Car", "Lamp", "ALL"):
                for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 100000)):
                    subset = [r for r in rows if (cls == "ALL" or r["class"] == cls) and lo <= r["input_min_side"] < hi]
                    if not subset:
                        continue
                    missed = [r for r in subset if r["status"] != "detected"]
                    bins.append({"model": mode, "checkpoint": ck, "cls": cls, "shortside_bin": f"{lo}-{hi}",
                        "GT": len(subset), "images": len({r["image"] for r in subset}), "proxy_groups": len({r["proxy_group"] for r in subset}),
                        "missed": len(missed), "miss_rate": len(missed) / len(subset),
                        "low_conf": sum(r["status"] == "below_confidence" for r in missed),
                        "poor_candidates": sum(.1 <= r["best_candidate_iou"] < .5 for r in missed)})
    save_csv(a.output / "shortside_bins.csv", bins)
    partitions = []
    for mode in ("stock", "match"):
        for ck in ("best", "last"):
            subset = [r for r in gt_rows if r["model"] == mode and r["checkpoint"] == ck]
            for cls in ("ALL", *names.values()):
                for size in ("all", "small", "medium", "large"):
                    rows = [r for r in subset if (cls == "ALL" or r["class"] == cls) and (size == "all" or r["area"] == size)]
                    missed = [r for r in rows if r["status"] != "detected"]
                    partitions.append({"model": mode, "checkpoint": ck, "class": cls, "area": size, "GT": len(rows),
                        "missed_at_025": len(missed), "GT_with_iou50_candidate": sum(r["best_candidate_iou"] >= .5 for r in rows),
                        "miss_with_low_score_iou50": sum(r["status"] == "below_confidence" for r in missed),
                        "miss_with_candidate_iou01_to05": sum(.1 <= r["best_candidate_iou"] < .5 for r in missed),
                        "miss_without_same_class_iou01": sum(r["best_candidate_iou"] < .1 for r in missed),
                        "missed_images": len({r["image"] for r in missed}), "missed_proxy_groups": len({r["proxy_group"] for r in missed})})
    save_csv(a.output / "failure_groups.csv", partitions)
    persistent = []
    for g in gt["annotations"]:
        status = {key: value[g["id"]]["status"] for key, value in state_maps.items()}
        if all(s != "detected" for s in status.values()):
            persistent.append({"annotation_id": g["id"], "image": images[g["image_id"]]["file_name"], "class": names[g["category_id"]],
                "area": size_bin(g["area"]), "bbox": g["bbox"], "statuses": status})
    result = {"warning": "Exploratory validation diagnostics. GT-assisted interventions are unattainable comparisons, not deployable improvements, not additive, and not TIDE. Only post-NMS predictions available; no causal claim about fusion. Same-seed best/last are not independent repetitions. Proxy groups are not verified independent scenes.",
        "scenarios": scenarios, "persistent_misses": persistent,
        "persistent_counts": dict(Counter((r["class"] + "/" + r["area"]) for r in persistent))}
    (a.output / "problem_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("PERSISTENT", len(persistent), result["persistent_counts"], flush=True)


if __name__ == "__main__":
    main()
