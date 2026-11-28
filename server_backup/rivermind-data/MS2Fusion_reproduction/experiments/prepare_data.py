"""Convert the uploaded LLVIP/M3FD archives for an explicitly adapted protocol.

LLVIP keeps its official test set. Validation is held out by two-digit filename
prefix from the official training set. M3FD uses deterministic 20-frame index
blocks as proxy groups, not verified independent scenes or an official split.
"""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from PIL import Image
import yaml


M3FD_CROSS_SPLIT_DUPLICATES = {"01300": "Exact RGB duplicate of validation 00536 and exact IR duplicate of validation 00539"}


def bucket(key):
    return int(hashlib.sha256(("MS2Fusion-adapted-v1:" + key).encode()).hexdigest()[:8], 16) % 10


def prepare(archive, output, dataset, limit, legacy_split=False):
    names = ["person"] if dataset == "LLVIP" else ["People", "Car", "Bus", "Lamp", "Motorcycle", "Truck"]
    classes = {name: index for index, name in enumerate(names)}
    counts, changed, degenerate, sizes = Counter(), [], [], Counter()
    records = []
    exclusions = {}
    with ZipFile(archive) as z:
        members = set(z.namelist())
        if dataset == "LLVIP":
            images = sorted(n for n in members if n.startswith("LLVIP/visible/") and n.endswith(".jpg"))
        else:
            images = sorted(n for n in members if n.startswith("vi/") and n.endswith(".png"))
        for rgb_name in images:
            stem = Path(rgb_name).stem
            if dataset == "M3FD" and not legacy_split and stem in M3FD_CROSS_SPLIT_DUPLICATES:
                exclusions[stem] = M3FD_CROSS_SPLIT_DUPLICATES[stem]
                continue
            if dataset == "LLVIP":
                split = "test" if "/test/" in rgb_name else ("val" if bucket(stem[:2]) < 2 else "train")
                group = stem[:2]
                ir_name = rgb_name.replace("/visible/", "/infrared/")
                label_name = f"LLVIP/Annotations/{stem}.xml"
            else:
                group = f"{int(stem) // 20:04d}"
                fold = bucket(group)
                split = "test" if fold == 0 else ("val" if fold == 1 else "train")
                ir_name, label_name = f"ir/{stem}.png", f"Annotation/{stem}.xml"
            if limit and counts[split] >= limit:
                continue
            if ir_name not in members or label_name not in members:
                raise ValueError(f"Unpaired sample: {rgb_name}")
            annotation = ET.fromstring(z.read(label_name))
            width, height = (int(annotation.findtext("size/" + k)) for k in ("width", "height"))
            rgb, ir = z.read(rgb_name), z.read(ir_name)
            for modality, raw in (("visible", rgb), ("infrared", ir)):
                with Image.open(BytesIO(raw)) as image:
                    if image.size != (width, height):
                        raise ValueError(f"Dimension mismatch: {modality}/{stem}")
                target = output / modality / split / Path(rgb_name).name
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(raw).digest():
                        raise ValueError(f"Existing file differs: {target}")
                else:
                    target.write_bytes(raw)
            labels = []
            for obj in annotation.findall("object"):
                class_id = classes[obj.findtext("name")]
                box = obj.find("bndbox")
                original = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                x1, y1, x2, y2 = clipped = [max(0, min(v, bound)) for v, bound in zip(original, (width, height, width, height))]
                if clipped != original:
                    changed.append({"sample": stem, "old": original, "clipped": clipped})
                if x1 >= x2 or y1 >= y2:
                    degenerate.append({"sample": stem, "class": obj.findtext("name"), "xyxy": clipped})
                    continue
                area = (x2 - x1) * (y2 - y1)
                size = "small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large")
                sizes[(split, size)] += 1
                labels.append(f"{class_id} {(x1+x2)/(2*width):.9f} {(y1+y2)/(2*height):.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}")
            target = output / "labels" / split / (stem + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            records.append({"id": stem, "split": split, "proxy_group": group, "objects": len(labels), "rgb_sha256": hashlib.sha256(rgb).hexdigest(), "ir_sha256": hashlib.sha256(ir).hexdigest()})
            counts[split] += 1
            if len(records) % 500 == 0:
                print(dataset, len(records), dict(counts), flush=True)
    if set(counts) != {"train", "val", "test"}:
        raise ValueError(f"Incomplete split: {dict(counts)}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    (output / "manifest.jsonl").write_text(manifest, encoding="utf-8")
    by_hash = {}
    for record in records:
        for modality in ("rgb", "ir"):
            by_hash.setdefault((modality, record[f"{modality}_sha256"]), set()).add(record["split"])
    overlap_counts = Counter(modality for (modality, _), splits in by_hash.items() if len(splits) > 1)
    if overlap_counts and not legacy_split:
        raise ValueError(f"Cross-split exact image duplicates: {dict(overlap_counts)}")
    summary = {"dataset": dataset, "source_archive": str(archive), "class_names": names, "pairs": dict(counts), "boxes_by_size_original_pixels": {f"{split}/{size}": count for (split, size), count in sizes.items()}, "clipped_boxes": changed, "excluded_nonpositive_boxes": degenerate, "excluded_duplicate_samples": exclusions, "cross_split_exact_images": dict(overlap_counts), "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(), "limit_per_split": limit, "protocol": __doc__, "coordinates": "Raw XML continuous xyxy, clipped to image bounds; no minus-one conversion; difficult objects included. Adapted protocol, not asserted identical to author labels."}
    (output / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for evaluation_split in ("val", "test"):
        config = {"path": str(output), "train_rgb": str(output / "visible/train"), "train_ir": str(output / "infrared/train"), "val_rgb": str(output / "visible" / evaluation_split), "val_ir": str(output / "infrared" / evaluation_split), "nc": len(names), "names": names}
        (output / f"{dataset.lower()}_{evaluation_split}.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("LLVIP", "M3FD"), required=True)
    parser.add_argument("--limit-per-split", type=int, default=0, help="Nonzero only for engineering smoke data")
    parser.add_argument("--legacy-split", action="store_true", help="Only reproduce the first engineering smoke split, including known duplicates")
    args = parser.parse_args()
    if args.limit_per_split < 0:
        parser.error("--limit-per-split must be nonnegative")
    source = args.archives / ("LLVIP.zip" if args.dataset == "LLVIP" else "M3FD/M3FD_Detection.zip")
    output = args.output.resolve() / args.dataset
    if output.is_dir() and any(output.iterdir()):
        parser.error(f"Use a fresh output directory: {output}")
    prepare(source.resolve(strict=True), output, args.dataset, args.limit_per_split, args.legacy_split)


if __name__ == "__main__":
    main()
