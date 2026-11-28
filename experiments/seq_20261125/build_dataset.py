"""以视频序列为单位冻结 Mendeley 划分，保留原数据与全部历史实验。"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/root/rivermind-fs/mendeley_split")
    ap.add_argument("--target", default="/root/rivermind-fs/mendeley_seq_v1")
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    source, target, run = Path(args.source), Path(args.target), Path(args.run)
    manifest_path = target / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        assert prior["protocol"] == "sequence-disjoint-v1"
        for split, records in prior["frames"].items():
            for r in records:
                for sub in ("images", "images_ir", "labels", "labels_ir"):
                    fn = r["stem"] + (r["suffix"] if "images" in sub else ".txt")
                    assert (target / sub / split / fn).is_file()
        print("DATASET_ALREADY_FROZEN", prior["manifest_sha256"])
        return
    assert not target.exists() or not list(target.iterdir()), "target is nonempty without a frozen manifest"
    frames = []
    stems = set()
    for split in ("train", "val", "test"):
        records = json.loads((source / "metadata" / (split + ".json")).read_text())["frames"]
        cache = np.load(source / "labels" / (split + ".cache"), allow_pickle=True).item()
        shape_map = {Path(r["im_file"]).stem: tuple(r["shape"]) for r in cache["labels"]}
        for im in sorted((source / "images" / split).iterdir()):
            if im.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            assert im.stem not in stems, f"duplicate stem: {im.stem}"
            stems.add(im.stem)
            meta = records[im.stem]
            assert meta["valid_rgb"] and meta["valid_ir"], "this protocol expects a valid aligned pair"
            paths = {"images": im, "images_ir": source / "images_ir" / split / im.name,
                     "labels": source / "labels" / split / (im.stem + ".txt"),
                     "labels_ir": source / "labels_ir" / split / (im.stem + ".txt")}
            assert all(p.is_file() for p in paths.values()), paths
            labels = []
            for line in paths["labels"].read_text().splitlines():
                v = [float(x) for x in line.split()]
                assert len(v) == 5 and v[0] == 0 and all(0 <= x <= 1 for x in v[1:])
                labels.append(v)
            h, w = shape_map[im.stem]
            sides = [float(np.sqrt(v[3] * v[4] * h * w) * 640 / max(h, w)) for v in labels]
            frames.append({"stem": im.stem, "suffix": im.suffix, "source_split": split,
                           "sequence": str(meta["sequence"]), "frame_index": int(meta["frame_index"]),
                           "metadata": meta, "shape": [h, w], "sides640": sides,
                           "paths": {k: str(v.resolve()) for k, v in paths.items()}})
    print("SCANNED", len(frames), "frames", flush=True)

    def hashes(r):
        r["sha256"] = {k: sha_file(v) for k, v in r["paths"].items()}
        return r

    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(hashes, frames))
    by_seq = defaultdict(list)
    for r in frames:
        by_seq[r["sequence"]].append(r)

    # Exact duplicate RGB frames keep their sequences in one group as well.
    parents = {k: k for k in by_seq}

    def find(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    seen = {}
    for r in frames:
        digest = r["sha256"]["images"]
        if digest in seen:
            a, b = find(r["sequence"]), find(seen[digest])
            parents[max(a, b)] = min(a, b)
        else:
            seen[digest] = r["sequence"]
    groups = defaultdict(list)
    for seq, rows in by_seq.items():
        groups[find(seq)].extend(rows)
    ids = sorted(groups)
    assert len(ids) >= 20, "not enough independent groups for three splits"
    vec = []
    for k in ids:
        rows = groups[k]
        sides = [v for r in rows for v in r["sides640"]]
        vec.append([len(rows), sum(not r["sides640"] for r in rows),
                    sum(v < 8 for v in sides), sum(8 <= v < 16 for v in sides),
                    sum(16 <= v < 32 for v in sides), sum(v >= 32 for v in sides)])
    vec = np.asarray(vec, dtype=float)
    n_train = round(len(ids) * 0.68627451)
    n_val = (len(ids) - n_train) // 2
    ratios = np.array([0.7, 0.15, 0.15])
    desired = ratios[:, None] * vec.sum(0)[None, :]
    weights = np.array([3.0, 0.8, 0.3, 2.0, 1.0, 1.0])
    rng = np.random.default_rng(20261125)
    best = None
    # Only counts/scale/background stratification; no images' model predictions or scores.
    for _ in range(50000):
        order = rng.permutation(len(ids))
        parts = (order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:])
        counts = np.stack([vec[a].sum(0) for a in parts])
        if np.any(counts[1:, 2] < 5) or np.any(counts[1:, 2:4].sum(1) < 100):
            continue
        score = float((((counts - desired) / np.maximum(desired, 10)) ** 2 * weights).sum())
        if best is None or score < best[0]:
            best = score, parts, counts
    assert best is not None, "cannot stratify the current independent sequence groups"
    assigned = {}
    stats = {}
    for split, inds, counts in zip(("train", "val", "test"), best[1], best[2]):
        rows = sorted((r for i in inds for r in groups[ids[i]]), key=lambda r: (r["sequence"], r["frame_index"]))
        assigned[split] = rows
        seqs = sorted(set(r["sequence"] for r in rows))
        stats[split] = {"images": int(counts[0]), "backgrounds": int(counts[1]),
                        "lt8": int(counts[2]), "8to16": int(counts[3]),
                        "16to32": int(counts[4]), "ge32": int(counts[5]), "sequences": seqs}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(stats[a]["sequences"]) & set(stats[b]["sequences"])
        assert not {r["sha256"]["images"] for r in assigned[a]} & {r["sha256"]["images"] for r in assigned[b]}
        assert not {r["sha256"]["images_ir"] for r in assigned[a]} & {r["sha256"]["images_ir"] for r in assigned[b]}
    target.mkdir(parents=True, exist_ok=True)
    (target / "metadata").mkdir(exist_ok=True)
    (target / "lists").mkdir(exist_ok=True)
    for split, rows in assigned.items():
        for sub in ("images", "images_ir", "labels", "labels_ir"):
            (target / sub / split).mkdir(parents=True, exist_ok=True)
        for r in rows:
            for sub, src in r["paths"].items():
                fn = r["stem"] + (r["suffix"] if "images" in sub else ".txt")
                dst = target / sub / split / fn
                if "images" in sub:
                    dst.symlink_to(src)
                else:
                    dst.write_bytes(Path(src).read_bytes())
        atomic_json(target / "metadata" / (split + ".json"), {"version": 1, "split": split,
                    "frames": {r["stem"]: r["metadata"] for r in rows}})
        (target / "lists" / (split + ".txt")).write_text("\n".join(str(target / "images" / split / (r["stem"] + r["suffix"])) for r in rows) + "\n")
    data = {"path": str(target), "train": "images/train", "val": "images/val", "test": "images/test",
            "modality": {"rgb": "images", "ir": "images_ir"}, "modality_used": ["rgb", "ir"],
            "labels": {"rgb": "labels", "ir": "labels_ir"}, "frame_metadata": "metadata", "pair_policy": "any",
            "channels": 3, "Xch": 3, "nc": 1, "names": {0: "UAV"}}
    data_text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    (target / "data.yaml").write_text(data_text, encoding="utf-8")
    manifest = {"protocol": "sequence-disjoint-v1", "selection_seed": 20261125,
                "source": str(source.resolve()), "target": str(target.resolve()),
                "stratification": "sequence groups plus duplicate-RGB grouping; 50000 count-only candidates",
                "data_sha256": hashlib.sha256(data_text.encode()).hexdigest(), "stats": stats, "frames": assigned}
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    atomic_json(manifest_path, manifest)
    run.mkdir(parents=True, exist_ok=True)
    atomic_json(run / "split_summary.json", {"manifest_sha256": manifest["manifest_sha256"], "stats": stats,
                "sequence_disjoint": True, "rgb_duplicate_disjoint": True, "ir_duplicate_disjoint": True, "total_images": len(frames)})
    print(json.dumps({"manifest_sha256": manifest["manifest_sha256"], "stats": stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
