"""Paired post-NMS detection diagnostics; this is not the TIDE algorithm."""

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


def size_bin(area):
    return "small" if area < 1024 else "medium" if area < 9216 else "large"


def iou(box, other):
    x, y, w, h = box
    xx, yy, ww, hh = other
    intersection = max(0, min(x + w, xx + ww) - max(x, xx)) * max(0, min(y + h, yy + hh) - max(y, yy))
    union = w * h + ww * hh - intersection
    return intersection / union if union > 0 else 0.0


def diagnose_image(gt, predictions, confidence=0.25):
    """Greedy score-ordered matching within class, with mutually exclusive errors."""
    ordered = sorted(predictions, key=lambda p: -p["score"])
    overlaps = [[iou(p["bbox"], g["bbox"]) for g in gt] for p in ordered]
    matched, false_positives = {}, []
    for pi, p in enumerate(ordered):
        if p["score"] < confidence:
            continue
        candidates = [j for j, g in enumerate(gt) if j not in matched and g["category_id"] == p["category_id"] and overlaps[pi][j] >= 0.5]
        if candidates:
            j = max(candidates, key=lambda j: overlaps[pi][j])
            matched[j] = {"score": p["score"], "iou": overlaps[pi][j], "bbox": p["bbox"]}
            continue
        same = max((v for v, g in zip(overlaps[pi], gt) if g["category_id"] == p["category_id"]), default=0)
        other = max((v for v, g in zip(overlaps[pi], gt) if g["category_id"] != p["category_id"]), default=0)
        error = ("duplicate" if same >= 0.5 else "classification" if other >= 0.5 else
                 "localization" if same >= 0.1 else "class_and_localization" if other >= 0.1 else "background")
        false_positives.append({"error": error, "category_id": p["category_id"], "score": p["score"], "bbox": p["bbox"]})
    states = {}
    for j, g in enumerate(gt):
        same = [(overlaps[i][j], p["score"]) for i, p in enumerate(ordered) if p["category_id"] == g["category_id"]]
        if j in matched:
            state = {"status": "detected", **matched[j]}
        elif any(v >= 0.5 and score >= confidence for v, score in same):
            state = {"status": "matching_competition"}
        elif any(v >= 0.5 for v, score in same):
            state = {"status": "below_confidence"}
        elif any(overlaps[i][j] >= 0.5 and p["score"] >= confidence and p["category_id"] != g["category_id"] for i, p in enumerate(ordered)):
            state = {"status": "wrong_class"}
        elif any(0.1 <= v < 0.5 and score >= confidence for v, score in same):
            state = {"status": "poor_localization"}
        else:
            state = {"status": "no_eligible_detection"}
        states[g["id"]] = state
    return states, false_positives


def self_test():
    gt = [{"id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]}]
    def pred(b, score=.9, c=1):
        return {"bbox": b, "score": score, "category_id": c}
    states, fp = diagnose_image(gt, [pred([0, 0, 10, 10]), pred([0, 0, 10, 10], .8)])
    assert states[1]["status"] == "detected" and fp[0]["error"] == "duplicate"
    assert diagnose_image(gt, [pred([0, 0, 10, 10], .2)])[0][1]["status"] == "below_confidence"
    states, fp = diagnose_image(gt, [pred([0, 0, 10, 10], c=2)])
    assert states[1]["status"] == "wrong_class" and fp[0]["error"] == "classification"
    states, fp = diagnose_image(gt, [pred([6, 0, 10, 10])])
    assert states[1]["status"] == "poor_localization" and fp[0]["error"] == "localization"
    assert diagnose_image(gt, [pred([30, 30, 10, 10])])[1][0]["error"] == "background"
    crowded = gt + [{"id": 2, "category_id": 1, "bbox": [1, 0, 10, 10]}]
    states, _ = diagnose_image(crowded, [pred([0, 0, 10, 10])])
    assert sum(v["status"] == "detected" for v in states.values()) == 1
    assert states[2]["status"] == "matching_competition"
    assert diagnose_image([], [pred([0, 0, 10, 10])])[1][0]["error"] == "background"
    print("Diagnostics checked: one-to-one matching, duplicates, class/location errors, low confidence and empty GT.")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coco_breakdown(reference, detections):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = reference
        coco.createIndex()
        if detections:
            result = coco.loadRes(detections)
        else:
            result = COCO()
            result.dataset = {**reference, "annotations": []}
            result.createIndex()
        ev = COCOeval(coco, result, "bbox")
        ev.evaluate()
        ev.accumulate()
    rows = []
    def mean_valid(values):
        values = values[values >= 0]
        return float(values.mean()) if values.size else None
    names = {c["id"]: c["name"] for c in reference["categories"]}
    for ci, cat in enumerate(ev.params.catIds):
        for ai, (label, (lo, hi)) in enumerate(zip(ev.params.areaRngLbl, ev.params.areaRng)):
            # COCO includes shared boundary areas; fixed-threshold diagnostics use disjoint bins.
            annotations = [g for g in reference["annotations"] if g["category_id"] == cat and lo <= g["area"] <= hi]
            precision = ev.eval["precision"][:, :, ci, ai, -1]
            rows.append({"class": names[cat], "area": label, "gt_boxes": len(annotations),
                         "gt_images": len({g["image_id"] for g in annotations}),
                         "AP": mean_valid(precision), "AP50": mean_valid(precision[0]),
                         "AP75": mean_valid(precision[5]), "AR100": mean_valid(ev.eval["recall"][:, ci, ai, -1])})
    return rows


def analyze(a):
    modes = tuple(a.modes)
    if "stock" not in modes or "match" not in modes or len(set(modes)) != len(modes):
        raise ValueError("Include unique stock and match modes for paired analysis")
    reference, models, metrics = None, {}, {}
    for mode in modes:
        directory = a.input / mode
        meta = json.loads((directory / "eval.json").read_text())
        ref = json.loads((directory / "eval_annotations.json").read_text())
        pred = json.loads((directory / "eval_predictions.json").read_text())
        if reference is None:
            reference = ref
        elif reference != ref:
            raise RuntimeError("Models were evaluated against different annotations")
        if metrics and any(meta[k] != metrics["stock"][k] for k in ("manifest_sha256", "split", "pairs", "conf_thres", "nms_iou", "ir_shift_input_px")):
            raise RuntimeError("Evaluation protocols differ")
        metrics[mode] = meta
        models[mode] = pred
    a.output.mkdir(parents=True, exist_ok=True)
    categories = {c["id"]: c["name"] for c in reference["categories"]}
    image_names = {i["id"]: i["file_name"] for i in reference["images"]}
    by_image = defaultdict(list)
    for g in reference["annotations"]:
        by_image[g["image_id"]].append(g)
    class_rows, metric_rows = [], []
    status_by_threshold, results, operating_points = {}, {}, {}
    for mode, preds in models.items():
        class_rows.extend({"model": mode, **row} for row in coco_breakdown(reference, preds))
        grouped = defaultdict(list)
        for p in preds:
            grouped[p["image_id"]].append(p)
        status_by_threshold[mode] = {}
        results[mode] = {}
        for threshold in (.001, .10, .25, .50):
            states, fp = {}, []
            for image in reference["images"]:
                state, false = diagnose_image(by_image[image["id"]], grouped[image["id"]], threshold)
                states.update(state)
                fp.extend({"image_id": image["id"], **p} for p in false)
            status_by_threshold[mode][threshold] = states
            if threshold == .001:
                operating_points[mode] = (states, fp)
                continue
            fp_counts = dict(Counter(p["error"] for p in fp))
            tp = sum(s["status"] == "detected" for s in states.values())
            n_above = sum(p["score"] >= threshold for p in preds)
            assert tp + len(fp) == n_above
            assert len(states) == len(reference["annotations"])
            results[mode][str(threshold)] = {"TP": tp, "FP": len(fp), "FN": len(states) - tp,
                "precision": tp / max(1, tp + len(fp)), "recall": tp / len(states),
                "FP_per_image": len(fp) / len(reference["images"]), "false_positive_types": fp_counts,
                "gt_status_counts": dict(Counter(s["status"] for s in states.values()))}
            for cid, cname in [(None, "ALL"), *categories.items()]:
                for size in ("all", "small", "medium", "large"):
                    subset = [g for g in reference["annotations"] if (cid is None or g["category_id"] == cid) and (size == "all" or size_bin(g["area"]) == size)]
                    counts = Counter(states[g["id"]]["status"] for g in subset)
                    metric_rows.append({"model": mode, "confidence": threshold, "class": cname, "area": size,
                        "gt": len(subset), "tp": counts["detected"], "recall": counts["detected"] / len(subset) if subset else None,
                        **{s: counts[s] for s in ("below_confidence", "wrong_class", "poor_localization", "matching_competition", "no_eligible_detection")}})
    paired, transitions = [], {}
    for threshold in (.10, .25, .50):
        pair_counts = Counter()
        for g in reference["annotations"]:
            baseline = status_by_threshold["stock"][threshold][g["id"]]
            match = status_by_threshold["match"][threshold][g["id"]]
            b, m = baseline["status"] == "detected", match["status"] == "detected"
            transition = "both" if b and m else "gained" if m else "lost" if b else "neither"
            pair_counts[(size_bin(g["area"]), transition)] += 1
            paired.append({"confidence": threshold, "annotation_id": g["id"], "image": image_names[g["image_id"]],
                "class": categories[g["category_id"]], "area": size_bin(g["area"]), "transition": transition,
                "stock_status": baseline["status"], "match_status": match["status"],
                "stock_iou": baseline.get("iou"), "match_iou": match.get("iou"),
                "stock_score": baseline.get("score"), "match_score": match.get("score")})
        transitions[str(threshold)] = {size: {state: pair_counts[(size, state)] for state in ("both", "gained", "lost", "neither")} for size in ("small", "medium", "large")}
    write_csv(a.output / "class_size_metrics.csv", class_rows)
    write_csv(a.output / "threshold_diagnostics.csv", metric_rows)
    write_csv(a.output / "paired_gt_outcomes.csv", paired)
    fp_budget = results["stock"]["0.25"]["FP"]
    matched_fp = {}
    gt_by_id = {g["id"]: g for g in reference["annotations"]}
    for mode in modes:
        states, fp = operating_points[mode]
        scores = sorted((p["score"] for p in fp), reverse=True)
        threshold = float(np.nextafter(scores[fp_budget], np.inf)) if len(scores) > fp_budget else .001
        retained = [gid for gid, state in states.items() if state["status"] == "detected" and state["score"] >= threshold]
        false_count = sum(score >= threshold for score in scores)
        matched_fp[mode] = {"score_threshold": threshold, "TP": len(retained), "FP": false_count,
            "recall": len(retained) / len(gt_by_id), "FP_per_image": false_count / len(reference["images"]),
            "size_tp": {size: sum(size_bin(gt_by_id[gid]["area"]) == size for gid in retained) for size in ("small", "medium", "large")}}
        assert false_count <= fp_budget
    summary = {"manifest_sha256": metrics["stock"]["manifest_sha256"], "pairs": len(reference["images"]),
        "ground_truth_boxes": len(reference["annotations"]), "thresholds": [.10, .25, .50],
        "matching_iou": .5, "localization_lower_iou": .1,
        "definition": "Post-NMS score-greedy class-aware one-to-one matching; not TIDE. Main descriptive threshold 0.25, sensitivity at 0.10/0.50. FP bins are mutually exclusive. Missing GT statuses follow the priority implemented in diagnose_image. COCO metrics use all exported detections >=0.001, maxDets=100 per category. Diagnostic matching uses all exported detections above threshold, with disjoint GT size bins.",
        "epochs": a.epochs,
        "limitations": f"Single seed, {a.epochs} epochs, adapted proxy-group split; diagnostics describe checkpoint behavior, not causal effects. Low-confidence/NMS-filtered candidates are unavailable. Fixed-threshold recall is not COCO AR.",
        "models": {mode: {"checkpoint": metrics[mode]["checkpoint"], "coco": metrics[mode]["metrics"], "diagnostics": results[mode]} for mode in modes},
        "stock_vs_match": transitions,
        "matched_fp_budget": {"budget": fp_budget, "selection": "Lowest threshold within each model's post-NMS predictions with FP count no larger than stock at confidence 0.25. Ties kept together. Descriptive validation-only operating points, not deployment threshold estimates.", "models": matched_fp}}
    (a.output / "error_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--modes", nargs="+", choices=("stock", "center", "spatial", "match"), default=("stock", "center", "spatial", "match"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        if a.input is None or a.output is None:
            p.error("--input and --output are required")
        analyze(a)


if __name__ == "__main__":
    main()
