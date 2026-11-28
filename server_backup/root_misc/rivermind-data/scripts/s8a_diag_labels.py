#!/usr/bin/env python3
"""S8a 数据层 + 标注质量 + 分布覆盖度 深度核查。"""
import json, os, random
from pathlib import Path
from collections import Counter

DATA = Path("/root/rivermind-data/uav_data_v2")

print("=" * 90)
print("1) 四目录配对完整性 + 标注非空统计")
print("=" * 90)
for split in ("train", "val", "test"):
    img = {p.stem for p in (DATA / "images" / split).glob("*.jpg")}
    imr = {p.stem for p in (DATA / "images_ir" / split).glob("*.jpg")}
    lb = {p.stem for p in (DATA / "labels" / split).glob("*.txt")}
    lr = {p.stem for p in (DATA / "labels_ir" / split).glob("*.txt")}
    md = json.load((DATA / "metadata" / f"{split}.json").open())
    md_keys = set(md.get("frames", md).keys())
    print(f"--- {split} ---")
    print(f"  images={len(img)} images_ir={len(imr)} labels={len(lb)} labels_ir={len(lr)} metadata={len(md_keys)}")
    print(f"  配对(stem 全一致): img==imr:{img==imr}  img==lb:{img==lb}  img==md:{img==md_keys}")
    for name, s in (("labels", lb), ("labels_ir", lr)):
        empty = sum(1 for st in s if (DATA / ("labels" if name == "labels" else "labels_ir") / split / f"{st}.txt").stat().st_size == 0)
        print(f"  {name}: 总数={len(s)} 空={empty} 非空={len(s)-empty}")

print()
print("=" * 90)
print("2) 标签内容合法性（类别/坐标/宽高）")
print("=" * 90)
for split in ("train", "val", "test"):
    for lname in ("labels", "labels_ir"):
        cls_seen = Counter()
        bad = 0
        n_box = 0
        n_files = 0
        samples = list((DATA / lname / split).glob("*.txt"))
        random.seed(0)
        for p in samples:
            txt = p.read_text().strip()
            if not txt:
                continue
            n_files += 1
            for ln in txt.splitlines():
                parts = ln.split()
                if len(parts) != 5:
                    bad += 1
                    continue
                c, x, y, w, h = parts
                cls_seen[int(c)] += 1
                n_box += 1
                vals = [float(x), float(y), float(w), float(h)]
                if any(v < 0 or v > 1.0001 for v in vals) or float(w) <= 0 or float(h) <= 0:
                    bad += 1
        print(f"  {split}/{lname}: 非空文件={n_files} 总框={n_box} 类别分布={dict(cls_seen)} 异常行={bad}")

print()
print("=" * 90)
print("3) 模态覆盖度（metadata kind 分布）")
print("=" * 90)
for split in ("train", "val", "test"):
    md = json.load((DATA / "metadata" / f"{split}.json").open())
    frames = md.get("frames", md)
    kinds = Counter(v.get("kind", "?") if isinstance(v, dict) else "?" for v in frames.values())
    vr = Counter(bool(v.get("valid_rgb")) if isinstance(v, dict) else None for v in frames.values())
    vi = Counter(bool(v.get("valid_ir")) if isinstance(v, dict) else None for v in frames.values())
    print(f"  {split}: kind={dict(kinds)}  valid_rgb={dict(vr)}  valid_ir={dict(vi)}")

print()
print("=" * 90)
print("4) 目标尺度分布（框面积，判断小目标占比）")
print("=" * 90)
import statistics
for split in ("train",):
    for lname in ("labels", "labels_ir"):
        areas = []
        for p in (DATA / lname / split).glob("*.txt"):
            for ln in p.read_text().split():
                pass
            for ln in p.read_text().strip().splitlines():
                ps = ln.split()
                if len(ps) == 5:
                    areas.append(float(ps[3]) * float(ps[4]))
        if areas:
            areas.sort()
            n = len(areas)
            tiny = sum(1 for a in areas if a < 0.001)   # <0.1% 面积
            small = sum(1 for a in areas if 0.001 <= a < 0.01)
            mid = sum(1 for a in areas if 0.01 <= a < 0.1)
            large = sum(1 for a in areas if a >= 0.1)
            print(f"  {split}/{lname}: n={n} 中位面积={statistics.median(areas):.6f} "
                  f"tiny(<0.1%)={tiny}({tiny/n*100:.1f}%) small={small}({small/n*100:.1f}%) "
                  f"mid={mid}({mid/n*100:.1f}%) large={large}({large/n*100:.1f}%)")
