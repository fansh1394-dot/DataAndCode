"""冻结验证集判定线、条件派发种子确认；在选择完成前不读取test指标。"""
from __future__ import annotations

import argparse
import hashlib
import gzip
import json
from pathlib import Path

import numpy as np

SPEC = {
    "AsyncMild": {"prefix": "AsyncMild_seq", "method": "baseline", "async": True},
    "ScaleAssignV2": {"prefix": "ScaleAssignV2_seq", "method": "scale-v2", "async": False},
    "SelectiveDistillV2": {"prefix": "SelectiveDistillV2_seq", "method": "selective-distill", "async": False},
    "JointV2": {"prefix": "JointV2_seq", "method": "joint", "async": False},
}


def save(path, data):
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(p)


def metrics(run, name):
    base = run / "eval" / name / "val"
    clean = json.loads((base / "clean_640_detail.json").read_text())
    native = clean["native_ultralytics"]
    shift_rows = {p.name: json.loads(p.read_text())["native_ultralytics"]["metrics/fuse/metrics/mAP50-95(B)"]
                  for p in sorted(base.glob("*_640_detail.json")) if not p.name.startswith("clean_")}
    shifts = list(shift_rows.values())
    axis_mean = lambda axis: np.mean([value for key, value in shift_rows.items() if key.startswith(axis)]) if any(key.startswith(axis) for key in shift_rows) else None
    return {"AP": native["metrics/fuse/metrics/mAP50-95(B)"],
            "tiny_AP": clean["coco_area"]["lt16"]["AP50_95"], "AP75": clean["AP75_fuse"],
            "FP": clean["localization"]["false_positives_conf025_iou05"],
            "robust_mean": sum(shifts) / len(shifts) if shifts else None,
            "robust_x": axis_mean("x"), "robust_y": axis_mean("y"), "robust_rotate": axis_mean("rot")}


def gate(candidate, baseline, asynchronous):
    reasons = {"clean_delta": candidate["AP"] - baseline["AP"]}
    if asynchronous:
        reasons["robust_delta"] = candidate["robust_mean"] - baseline["robust_mean"]
        for axis in ("x", "y", "rotate"):
            reasons["robust_" + axis + "_delta"] = candidate["robust_" + axis] - baseline["robust_" + axis]
        directions_ok = all(reasons["robust_" + axis + "_delta"] >= -0.005 for axis in ("x", "y", "rotate"))
        return reasons["clean_delta"] >= -0.005 and reasons["robust_delta"] >= 0.02 and directions_ok, reasons
    reasons.update(tiny_delta=candidate["tiny_AP"] - baseline["tiny_AP"], AP75_delta=candidate["AP75"] - baseline["AP75"], FP_delta=candidate["FP"] - baseline["FP"])
    return reasons["clean_delta"] >= -0.005 and reasons["tiny_delta"] >= 0.01 and reasons["AP75_delta"] >= 0 and reasons["FP_delta"] <= 0, reasons


def mean(rows):
    return {k: sum(r[k] for r in rows) / len(rows) if all(r[k] is not None for r in rows) else None for k in rows[0]}


def sequence_bootstrap(run, prefix, draws=400):
    """三个固定种子内共享序列重采样；CI只描述证据，不用于反复调参。"""
    from evaluate import coco_summary

    manifest = json.loads(Path("/root/rivermind-fs/mendeley_seq_v1/manifest.json").read_text())
    seq_of = {r["stem"]: r["sequence"] for r in manifest["frames"]["val"]}
    sequences = sorted(set(seq_of.values()))
    prepared = []
    for seed in (0, 1, 2):
        pair = []
        for name in (f"M0_seq_b16_s{seed}", prefix + f"_b16_s{seed}"):
            with gzip.open(run / "eval" / name / "val/clean_640_detail.predictions.json.gz", "rt") as f:
                records = json.load(f)
            grouped = {seq: [] for seq in sequences}
            for r in records:
                grouped[seq_of[Path(r["file"]).stem]].append(r)
            pair.append(grouped)
        prepared.append(pair)
    rng = np.random.default_rng(20261125)
    tiny, overall = [], []
    for index in range(draws):
        chosen = rng.choice(sequences, len(sequences), replace=True)
        delta = []
        for pair in prepared:
            vals = [coco_summary([r for seq in chosen for r in grouped[seq]]) for grouped in pair]
            small = [v["lt16"]["AP50_95"] for v in vals]
            delta.append((small[1] - small[0] if all(x is not None for x in small) else np.nan,
                          vals[1]["all"]["AP50_95"] - vals[0]["all"]["AP50_95"]))
        tiny.append(float(np.mean([x[0] for x in delta])))
        overall.append(float(np.mean([x[1] for x in delta])))
        if index % 100 == 0:
            print("SEQUENCE_BOOTSTRAP", prefix, index, "/", draws, flush=True)
    return {"draws": draws, "seed": 20261125, "unit": "validation sequence", "fixed_model_seeds": [0, 1, 2],
            "tiny_AP_effective_draws": int(np.isfinite(tiny).sum()),
            "tiny_AP_delta_CI95": np.nanquantile(tiny, [0.025, 0.975]).tolist(),
            "overall_COCO_AP_delta_CI95": np.quantile(overall, [0.025, 0.975]).tolist(),
            "scope": "uncertainty from validation sequences conditional on the three trained seeds; not external-domain evidence"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--phase", choices=("diagnose", "select", "freeze", "summary"), required=True)
    args = ap.parse_args()
    run = Path(args.run)
    baseline = metrics(run, "M0_seq_b16_s0")
    if args.phase == "diagnose":
        diag = json.loads((run / "assignment_diagnostic.json").read_text())
        tiny = diag["summaries"].get("branch_criteria_o2o/fuse/lt16", {})
        low = json.loads((run / "eval/M0_seq_b16_s0/val/clean_640_detail.json").read_text())
        high = json.loads((run / "eval/M0_seq_b16_s0/val/clean_800_detail.json").read_text())
        r50 = low["localization"]["size"]["lt16"]["R50_conf025"] or 0
        r75 = low["localization"]["size"]["lt16"]["R75_conf025"] or 0
        deficit = r50 > 0 and r75 / r50 < 0.9
        scale = tiny.get("gt", 0) >= 20 and (tiny.get("zero_positive_fraction", 0) >= 0.05 or deficit)
        teacher_gain = high["coco_area"]["lt16"]["AP50_95"] - low["coco_area"]["lt16"]["AP50_95"]
        distill = teacher_gain >= 0.01 and high["native_ultralytics"]["metrics/fuse/metrics/mAP50-95(B)"] > baseline["AP"]
        save(run / "decisions.json", {"split": "train diagnostic + val only", "scale_v2": {"run": scale,
             "tiny_training_gt": tiny.get("gt", 0), "zero_positive_fraction": tiny.get("zero_positive_fraction"), "localization_gap_R75_over_R50": r75 / r50 if r50 else None},
             "selective_distill": {"run": distill, "teacher": "frozen M0_seq_s0 at 800", "val_tiny_AP_gain_800_vs640": teacher_gain,
                                  "requirement": ">=0.01 tiny AP gain and positive overall gain"}})
    elif args.phase == "select":
        result = {"baseline": baseline, "gates": {}, "confirm": [], "run_joint": False}
        for key, info in SPEC.items():
            name = info["prefix"] + "_b16_s0"
            if not (run / "eval" / name / "val/clean_640_detail.json").exists():
                continue
            passed, reasons = gate(metrics(run, name), baseline, info["async"])
            result["gates"][key] = {"pass": passed, **reasons}
            if passed:
                result["confirm"].append(info)
        result["run_joint"] = all(result["gates"].get(k, {}).get("pass", False) for k in ("ScaleAssignV2", "SelectiveDistillV2")) and "JointV2" not in result["gates"]
        save(run / "selection.json", result)
    elif args.phase == "freeze":
        selection = json.loads((run / "selection.json").read_text())
        base_rows = [metrics(run, f"M0_seq_b16_s{s}") for s in (0, 1, 2)]
        models = [{"name": f"M0_seq_b16_s{s}", "async": False} for s in (0, 1, 2)]
        report = {}
        for info in selection["confirm"]:
            vals = [metrics(run, info["prefix"] + f"_b16_s{s}") for s in (0, 1, 2)]
            passed, reasons = gate(mean(vals), mean(base_rows), info["async"])
            target = "robust_mean" if info["async"] else "tiny_AP"
            paired_positive = sum(a[target] > b[target] for a, b in zip(vals, base_rows))
            passed = passed and paired_positive >= 2
            report[info["prefix"]] = {"pass_mean_gate": passed, "paired_positive_seeds": paired_positive, **reasons}
            report[info["prefix"]]["sequence_bootstrap"] = sequence_bootstrap(run, info["prefix"])
            if passed:
                models.extend({"name": info["prefix"] + f"_b16_s{s}", "async": info["async"]} for s in (0, 1, 2))
        freeze = {"selection_basis": "validation only", "models": models, "confirmations": report}
        freeze["selection_sha256"] = hashlib.sha256(json.dumps(freeze, sort_keys=True).encode()).hexdigest()
        save(run / "finalists.json", freeze)
    else:
        finalists = json.loads((run / "finalists.json").read_text())
        results = []
        for item in finalists["models"]:
            p = run / "eval" / item["name"] / "test/clean_640_detail.json"
            z = json.loads(p.read_text())
            results.append({"name": item["name"], "metrics": z})
        save(run / "final_summary.json", {"selection_sha256": finalists["selection_sha256"], "split": "sequence-disjoint test",
             "results": results, "deployment_state": "requires independent ONNX/RKNN and physical board validation"})
    print("DECISION_PHASE_COMPLETE", args.phase, flush=True)


if __name__ == "__main__":
    main()
