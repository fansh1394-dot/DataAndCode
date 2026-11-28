"""Exploratory group-held-out linear quality probes on saved validation predictions.

This fits on validation folds for diagnosis, NOT a benchmark result. No detector
weights change, no test data, no claim that handcrafted cues represent fusion.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from audit_research_problem import evaluate
from analyze_checkpoint_errors import iou


def integral(x):
    return np.pad(x.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))


def rectangle_sum(s, rect):
    x0, y0, x1, y1 = rect
    return s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0]


def clip_rect(b, width, height):
    x0, y0, x1, y1 = b
    x0, y0 = max(0, min(width - 1, int(np.floor(x0)))), max(0, min(height - 1, int(np.floor(y0))))
    x1, y1 = max(x0 + 1, min(width, int(np.ceil(x1)))), max(y0 + 1, min(height, int(np.ceil(y1))))
    return x0, y0, x1, y1


def image_integrals(path):
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255
    gy, gx = np.gradient(a)
    edge = np.abs(gx) + np.abs(gy)
    return integral(a), integral(a * a), integral(edge), max(float(a.std()), .01), max(float(edge.mean()), .001)


def features(bbox, width, height, cache):
    x, y, w, h = bbox
    box = clip_rect((x, y, x + w, y + h), width, height)
    outer = clip_rect((x - .25 * w, y - .25 * h, x + 1.25 * w, y + 1.25 * h), width, height)
    n = (box[2] - box[0]) * (box[3] - box[1])
    no = (outer[2] - outer[0]) * (outer[3] - outer[1])
    s, s2, eg, std, edge_scale = cache
    mean = rectangle_sum(s, box) / n
    var = max(0, rectangle_sum(s2, box) / n - mean * mean)
    ring = (rectangle_sum(s, outer) - rectangle_sum(s, box)) / (no - n) if no > n else mean
    vec = [mean, np.sqrt(var) / std, (mean - ring) / std, abs(mean - ring) / std,
           rectangle_sum(eg, box) / n / edge_scale]
    for rect in ((x - 1, y, x + 2, y + h), (x + w - 1, y, x + w + 2, y + h),
                 (x, y - 1, x + w, y + 2), (x, y + h - 1, x + w, y + h + 2)):
        r = clip_rect(rect, width, height)
        vec.append(rectangle_sum(eg, r) / ((r[2] - r[0]) * (r[3] - r[1])) / edge_scale)
    return vec


def ridge_predict(train_x, train_y, test_x):
    mean, std = train_x.mean(0), train_x.std(0)
    std[std < 1e-6] = 1
    x = np.column_stack((np.ones(len(train_x)), np.clip((train_x - mean) / std, -10, 10)))
    xt = np.column_stack((np.ones(len(test_x)), np.clip((test_x - mean) / std, -10, 10)))
    regularizer = np.eye(x.shape[1]) * 1.0
    regularizer[0, 0] = 0
    coef = np.linalg.solve(x.T @ x + regularizer, x.T @ train_y)
    return xt @ coef


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    run = a.root / "runs/M3FD/stock_seed3407_clean_60e_b2"
    data = a.root / "data_clean/M3FD"
    meta = {r["id"]: r for r in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())}
    groups = sorted({v["proxy_group"] for v in meta.values() if v["split"] == "val"}, key=lambda g: hashlib.sha256(("quality-probe-3407:" + g).encode()).hexdigest())
    fold_map = {g: i % 5 for i, g in enumerate(groups)}
    all_results, fold_rows, support = {}, [], []
    for ck in ("best", "last"):
        gt = json.loads((run / f"coco_val_{ck}_annotations.json").read_text())
        preds = json.loads((run / f"coco_val_{ck}_predictions.json").read_text())
        anns, indexes = defaultdict(list), defaultdict(list)
        for g in gt["annotations"]:
            anns[g["image_id"]].append(g)
        for i, d in enumerate(preds):
            indexes[d["image_id"]].append(i)
        X = np.zeros((len(preds), 26), dtype=np.float64)
        y, folds = np.zeros(len(preds)), np.zeros(len(preds), dtype=int)
        categories = np.array([d["category_id"] for d in preds])
        image_fold = {}
        for im in gt["images"]:
            rgb = image_integrals(data / "visible/val" / im["file_name"])
            ir = image_integrals(data / "infrared/val" / im["file_name"])
            fold = fold_map[meta[Path(im["file_name"]).stem]["proxy_group"]]
            image_fold[im["id"]] = fold
            for i in indexes[im["id"]]:
                d = preds[i]
                x, yy, w, h = d["bbox"]
                score = float(np.clip(d["score"], 1e-6, 1 - 1e-6))
                geom = [score, np.log(score / (1 - score)), score * score, w / im["width"], h / im["height"],
                        np.log(max(w * h, 1)), np.log(max(w, .1) / max(h, .1)), min(w, h) * 640 / max(im["width"], im["height"])]
                X[i] = geom + features(d["bbox"], im["width"], im["height"], rgb) + features(d["bbox"], im["width"], im["height"], ir)
                y[i] = max((iou(d["bbox"], g["bbox"]) for g in anns[im["id"]] if g["category_id"] == d["category_id"]), default=0)
                folds[i] = fold
        assert np.isfinite(X).all() and np.isfinite(y).all()
        for fold in range(5):
            for cat in sorted(set(categories)):
                mask = (folds == fold) & (categories == cat)
                support.append({"checkpoint": ck, "fold": fold, "category": int(cat), "candidates": int(mask.sum()), "iou50_candidates": int((y[mask] >= .5).sum())})
        variants = {"raw": None, "score_only": list(range(3)), "score_geometry": list(range(8)),
                    "rgb": list(range(17)), "ir": list(range(8)) + list(range(17,26)), "dual": list(range(26))}
        results = {}
        for name, cols in variants.items():
            values = np.array([d["score"] for d in preds])
            if cols is not None:
                for fold in range(5):
                    for cat in sorted(set(categories)):
                        train = (folds != fold) & (categories == cat)
                        test = (folds == fold) & (categories == cat)
                        if not test.any():
                            continue
                        if train.sum() < len(cols) + 2:
                            raise RuntimeError(f"Insufficient training candidates {ck}/{fold}/{cat}")
                        values[test] = ridge_predict(X[train][:,cols], y[train], X[test][:,cols])
                # Monotonic transform keeps all ranks; raw score only breaks numerical ties.
                values = 1 / (1 + np.exp(-np.clip(values, -30, 30))) + 1e-8 * np.array([d["score"] for d in preds])
            changed = [{**d, "score": float(v)} for d, v in zip(preds, values)]
            results[name] = evaluate(gt, changed)
            for fold in range(5):
                ids = {im["id"] for im in gt["images"] if image_fold[im["id"]] == fold}
                sub = {**gt, "images": [im for im in gt["images"] if im["id"] in ids], "annotations": [g for g in gt["annotations"] if g["image_id"] in ids]}
                result = evaluate(sub, [d for d in changed if d["image_id"] in ids])
                fold_rows.append({"checkpoint": ck, "variant": name, "fold": fold, "images": len(ids), **result})
            print(ck, name, json.dumps(results[name]), flush=True)
        all_results[ck] = results
    for file, rows in (("fold_metrics.csv", fold_rows), ("fold_support.csv", support)):
        with (a.output / file).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {"protocol": "Exploratory fivefold cross-fitting on existing validation only. 20-index proxy groups kept intact; not verified scene independence. Separate ridge regression per predicted class, fixed lambda=1, target=max same-class GT IoU. Geometry and pixel statistics available at inference; all regression transforms fitted only on training folds. Same-seed best/last are not independent. No tuning or deployment claim.",
        "limitations": "Handcrafted linear probe cannot rule out useful learned features when negative; pooled out-of-fold ranking can depend on fold score calibration. Per-fold metrics are provided. This is not held-out benchmark AP and must not be reported as detector improvement. Input is post-NMS, so lost candidates cannot be recovered.",
        "group_folds": fold_map, "features": {"score_only": "score/logit/score squared", "score_geometry": "score plus normalized w/h, log area/aspect and input short side", "rgb_ir_each": "box mean/std/contrast, interior gradient and four boundary-band gradients"},
        "results": all_results}
    (a.output / "probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("QUALITY_PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
