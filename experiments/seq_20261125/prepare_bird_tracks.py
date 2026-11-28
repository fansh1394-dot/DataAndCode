"""为真实AVID轨迹实验冻结视频级清单；不用GT轨迹冒充检测跟踪结果。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/root/rivermind-fs/AVID")
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    source, run = Path(args.source), Path(args.run)
    out = run / "bird_tracks"
    out.mkdir(exist_ok=True)
    if (out / "manifest.json").exists():
        print("AVID_MANIFEST_ALREADY_FROZEN")
        return
    read = lambda split: [json.loads(line) for line in (source / "metadata" / ("videos_" + split + ".jsonl")).read_text().splitlines() if line.strip()]
    original = read("train")
    official_test = read("val")
    rng = np.random.default_rng(20261125)
    train, validation = [], []
    for category in ("bird", "drone"):
        group = sorted((r for r in original if r["classes_present"] == [category]), key=lambda x: x["video_id"])
        order = rng.permutation(len(group))
        n_val = max(1, round(0.2 * len(group)))
        validation += [group[int(i)] for i in order[:n_val]]
        train += [group[int(i)] for i in order[n_val:]]
    splits = {"train": train, "val": validation, "test": official_test}
    sets = {split: {r["video_id"] for r in rows} for split, rows in splits.items()}
    assert not sets["train"] & sets["val"] and not (sets["train"] | sets["val"]) & sets["test"]
    stats = {}
    records = {}
    for split, videos in splits.items():
        entries = []
        for video in sorted(videos, key=lambda r: r["video_id"]):
            official = "val" if split == "test" else "train"
            name = video["video_id"]
            rgb = source / "images/rgb" / official / name
            ir = source / "images/ir" / official / name
            labels = source / "labels" / official / name
            images = sorted(p for p in rgb.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
            assert len(images) == video["n_frames"], (name, len(images), video["n_frames"])
            missing = [p.name for p in images if not (ir / p.name).is_file() or not (labels / (p.stem + ".txt")).is_file()]
            assert not missing, (name, missing[:3])
            entries.append({**video, "role": split, "official_split": official, "rgb": str(rgb), "ir": str(ir), "labels_rgb": str(labels),
                            "first_file": images[0].name, "last_file": images[-1].name,
                            "ir_labels": None, "synthetic": False, "frame_time_seconds": None})
        records[split] = entries
        stats[split] = {"videos": len(entries), "frames": sum(r["n_frames"] for r in entries),
                        "bird_videos": sum(r["classes_present"] == ["bird"] for r in entries),
                        "drone_videos": sum(r["classes_present"] == ["drone"] for r in entries)}
    manifest = {"source": str(source), "seed": 20261125, "protocol": "official_train_video80_20_official_val_heldout_test",
                "videos": records, "stats": stats, "known_limits": ["no independent IR boxes", "weak alignment",
                "no real bird-drone cooccurrence/background-only guarantee", "physical seconds unavailable until fps verified"]}
    manifest["sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    # The server no longer contains the earlier bird/drone detector checkpoint.
    status = {"state": "data_ready_detector_checkpoint_missing", "manifest_sha256": manifest["sha256"], "stats": stats,
              "not_started": ["T0 single-frame class evidence", "T1 predicted-track vote", "T2 compensated motion", "T3 quality-weighted appearance-motion"],
              "requirements": ["frozen bird/drone detector with validation videos absent from its training set", "actual detections and predicted tracking cache", "verified frame timing before per-second motion or per-hour false alarms"],
              "ground_truth_trajectories_are_not_end_to_end_evidence": True}
    (out / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
