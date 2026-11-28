#!/bin/bash
# 序列级泄露检查（修正版）：掌握 metadata 真实结构后重做。
# 结构为 {"version":1,"split":"test","frames":{<stem>:{valid_rgb,valid_ir,kind,sequence,frame_index}}}
set -u
V2=/root/rivermind-data/uav_data_v2
/opt/conda/bin/python - <<'PY'
import json, os
from collections import Counter
V2 = "/root/rivermind-data/uav_data_v2"

splits, stems = {}, {}
for sp in ("train", "val", "test"):
    p = f"{V2}/metadata/{sp}.json"
    d = json.load(open(p, encoding="utf-8"))
    fr = d["frames"]
    seqs = {v.get("sequence") for v in fr.values()}
    kinds = Counter(v.get("kind") for v in fr.values())
    splits[sp] = seqs
    stems[sp] = set(fr.keys())
    print(f"[{sp:<5}] 帧数={len(fr):<6} 序列数={len(seqs):<4} kind分布={dict(kinds)}")

print()
print("===== 序列重叠矩阵（必须全为 0；这是困难子集结论有效性的前提） =====")
ks = sorted(splits)
bad = 0
for i, a in enumerate(ks):
    for b in ks[i+1:]:
        ov = splits[a] & splits[b]
        bad += len(ov)
        print(f"  {a:<6} ∩ {b:<6} = {len(ov):<4} {'OK' if not ov else '!!! 重叠 !!!'}")
        if ov:
            print("      示例:", sorted(ov)[:8])

print()
print("===== 帧级重叠矩阵（更严格：stem 唯一性） =====")
for i, a in enumerate(ks):
    for b in ks[i+1:]:
        ov = stems[a] & stems[b]
        print(f"  {a:<6} ∩ {b:<6} = {len(ov):<4} {'OK' if not ov else '!!! 重叠 !!!'}")

print()
print("===== 困难子集(1036) 归属核对 =====")
hk = json.load(open("/root/rivermind-data/uav_hard_test/frame_kinds.json", encoding="utf-8"))
hk = next(iter(hk.values()))
hset = set(hk.keys())
print("困难帧数:", len(hset))
print("  ∩ test  =", len(hset & stems["test"]))
print("  ∩ train =", len(hset & stems["train"]))
print("  ∩ val   =", len(hset & stems["val"]))
if hset <= stems["test"]:
    print("  OK: 困难帧全部来自 test split")
else:
    print("  [警告] 有帧不在 test:", list(hset - stems["test"])[:8])

# 困难帧所属序列，是否与 train 的序列相交
test_fr = json.load(open(f"{V2}/metadata/test.json", encoding="utf-8"))["frames"]
hseq = {test_fr[s]["sequence"] for s in hset if s in test_fr}
print()
print(f"困难帧覆盖序列数 = {len(hseq)}")
print(f"  与 train 序列相交 = {len(hseq & splits['train'])}  {'OK' if not (hseq & splits['train']) else '!!! 泄露 !!!'}")
print(f"  与 val   序列相交 = {len(hseq & splits['val'])}  {'OK' if not (hseq & splits['val']) else '!!! 泄露 !!!'}")

print()
print("===== 困难帧 kind 与 metadata 的 kind 一致性 =====")
mismatch = 0
for s, k in hk.items():
    if s in test_fr and test_fr[s]["kind"] != k:
        mismatch += 1
        if mismatch <= 5:
            print(f"  不一致: {s}  hard={k}  meta={test_fr[s]['kind']}")
print(f"  不一致数 = {mismatch} / {len(hset)}  {'OK' if mismatch == 0 else '[警告]'}")
print()
print("总序列重叠数(bad) =", bad)
PY
