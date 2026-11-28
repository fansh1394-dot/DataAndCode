"""仅用新train的固定无增强样本诊断分配；教师优势只在新val判断。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

P = Path(os.environ["MM_PROJ"])
sys.path.insert(0, str(P))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    # Same frozen model at 640 and 800 tests whether additional resolution contains usable signal.
    for size in (() if args.smoke else (640, 800)):
        subprocess.run([sys.executable, "-u", str(run / "evaluate.py"), "--run", str(run), "--name", "M0_seq_b16_s0",
                        "--split", "val", "--mode", "clean", "--imgsz", str(size)], check=True)

    from ultralytics import YOLOMM
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.yolo.multimodal.val import MultiModalDetectionValidator
    from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator

    datafile = Path("/root/rivermind-fs/mendeley_seq_v1/data.yaml")
    manifest = json.loads((datafile.parent / "manifest.json").read_text())
    rows = manifest["frames"]["train"]
    groups = [[], [], [], []]
    for r in rows:
        sides = r["sides640"]
        k = 0 if sides and min(sides) < 16 else 1 if sides and min(sides) < 32 else 2 if sides else 3
        groups[k].append(r)
    rng = np.random.default_rng(20261125)
    selected = []
    for group in groups:
        indices = rng.choice(len(group), min(32, len(group)), replace=False)
        selected.extend(group[int(i)] for i in indices)
    if args.smoke:
        selected = selected[:4]
    listfile = run / ("status/diagnostic_smoke_train4.txt" if args.smoke else "diagnostic_train128.txt")
    listfile.write_text("\n".join(str(datafile.parent / "images/train" / (r["stem"] + r["suffix"])) for r in selected) + "\n")
    data = check_det_dataset(str(datafile))
    data.update({k: v for k, v in yaml.safe_load(datafile.read_text()).items() if k not in data})
    device = "cpu" if args.smoke else "cuda:0"
    builder = MultiModalDetectionValidator(args={"imgsz": 640, "batch": 8, "workers": 2, "device": "cpu" if args.smoke else "0", "plots": False,
                                               "project": str(run / "diagnostic_artifacts"), "name": "loader"})
    builder.data, builder.stride = data, 32
    dataset = builder.build_dataset(str(listfile), mode="val", batch=8)
    loader = build_dataloader(dataset, batch=8, workers=2, shuffle=False, rank=-1)
    net = YOLOMM(str(P / "YOLO26/ResTest/M0_seq_b16_s0/weights/best.pt")).model.to(device).float()
    h = yaml.safe_load((P / "YOLO26/ResTest/M0_seq_b16_s0/args.yaml").read_text())
    net.args = types.SimpleNamespace(**h)
    criterion = net.init_criterion()
    observations = defaultdict(list)
    counts_before = {}

    def wrap(assigner, label):
        original = assigner.forward
        original_select = assigner.select_highest_overlaps

        def before(self, mask_pos, overlaps, n_max_boxes, align_metric):
            counts_before[id(self)] = mask_pos.sum(-1).detach().cpu().numpy()
            return original_select(mask_pos, overlaps, n_max_boxes, align_metric)

        def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
            result = original(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
            fg, gt_idx = result[3], result[4]
            if gt_bboxes.shape[1] == 0:
                return result
            candidates = self._select_candidates_in_gts_with_stride(anc_points, gt_bboxes, mask_gt) if self.stride is not None else self.select_candidates_in_gts(anc_points, gt_bboxes)
            for bi, gi in mask_gt.squeeze(-1).nonzero().tolist():
                box = gt_bboxes[bi, gi]
                side = float(torch.sqrt((box[2:] - box[:2]).prod().clamp_min(0)))
                bucket = "lt16" if side < 16 else "16to32" if side < 32 else "ge32"
                chosen = fg[bi] & (gt_idx[bi] == gi)
                levels = [int(chosen[:6400].sum()), int(chosen[6400:8000].sum()), int(chosen[8000:].sum())]
                observations[label + "/" + bucket].append({"candidates": int(candidates[bi, gi].sum()),
                    "before_stal": int(counts_before[id(self)][bi, gi]), "positive": int(chosen.sum()), "levels": levels})
            return result

        assigner.select_highest_overlaps = types.MethodType(before, assigner)
        assigner.forward = types.MethodType(forward, assigner)

    for group in ("branch_criteria", "branch_criteria_o2o"):
        for branch, loss in getattr(criterion, group).items():
            wrap(loss.assigner, group + "/" + branch)
    net.train()
    for module in net.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    val = DualHeadDetectionValidator(dataloader=loader, args={"device": "cpu" if args.smoke else "0", "imgsz": 640, "plots": False,
                                                          "project": str(run / "diagnostic_artifacts"), "name": "assignment"})
    val.device = torch.device(device)
    with torch.no_grad():
        for batch in loader:
            batch = val.preprocess(batch)
            criterion(net(batch["img"]), batch)
    summaries = {}
    for key, vals in observations.items():
        count = np.array([v["positive"] for v in vals])
        summaries[key] = {"gt": len(vals), "zero_positive_fraction": float((count == 0).mean()),
                          "positive_mean": float(count.mean()), "candidate_mean": float(np.mean([v["candidates"] for v in vals])),
                          "before_stal_mean": float(np.mean([v["before_stal"] for v in vals])),
                          "level_positive_sums": np.array([v["levels"] for v in vals]).sum(0).tolist()}
    result = {"split": "train_only", "images": len(selected), "augmentation": "none", "summaries": summaries,
              "scale_v2_scope": "fuse and fuse_ir assignment only; tiny ranking, IoU quality normalization"}
    (run / ("status/diagnostic_interface_smoke.json" if args.smoke else "assignment_diagnostic.json")).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
