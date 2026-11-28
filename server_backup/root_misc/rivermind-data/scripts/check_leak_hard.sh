#!/bin/bash
# 方法论基石检查：困难子集来自 test split，必须确认 test 的「序列」与 train 完全无重叠。
# 若序列重叠，则同序列的近邻帧会同时出现在训练/评测里，困难子集的结论将被泄露污染。
# 只读检查，不修改任何数据。
set -u
ROOT=/root/rivermind-data
V2="${ROOT}/uav_data_v2"

echo "===== A) v2 metadata 各 split 的序列数与帧数 ====="
/opt/conda/bin/python - <<'PY'
import json, os
from collections import Counter
V2 = "/root/rivermind-data/uav_data_v2"
splits = {}
for sp in ("train", "val", "test"):
    p = f"{V2}/metadata/{sp}.json"
    if not os.path.exists(p):
        print(f"[{sp}] MISSING {p}"); continue
    d = json.load(open(p, encoding="utf-8"))
    recs = d if isinstance(d, list) else d.get("records", d.get("frames", []))
    seqs = [r.get("sequence") for r in recs if isinstance(r, dict)]
    kinds = Counter(r.get("kind") for r in recs if isinstance(r, dict))
    splits[sp] = set(seqs)
    print(f"[{sp}] 帧数={len(recs)}  序列数={len(set(seqs))}  kind分布={dict(kinds)}")

print()
print("===== B) 序列重叠矩阵（必须全为 0） =====")
keys = sorted(splits)
for i, a in enumerate(keys):
    for b in keys[i+1:]:
        ov = splits[a] & splits[b]
        flag = "OK" if not ov else "!!! 重叠 !!!"
        print(f"  {a:<6} ∩ {b:<6} = {len(ov):<5} {flag}")
        if ov:
            print("      重叠序列示例:", sorted(ov)[:10])
PY

echo
echo "===== C) 困难子集(test) 的序列归属与帧数 ====="
/opt/conda/bin/python - <<'PY'
import json, os
from collections import Counter
p = "/root/rivermind-data/uav_hard_test/frame_kinds.json"
if not os.path.exists(p):
    print("MISSING", p); raise SystemExit
raw = json.load(open(p, encoding="utf-8"))
print("frame_kinds.json 顶层键(split):", list(raw.keys()))
kinds = next(iter(raw.values()))
print("帧数:", len(kinds), " 类别分布:", dict(Counter(kinds.values())))

# 与 test metadata 对照：困难帧是否都在 test 里
tp = "/root/rivermind-data/uav_data_v2/metadata/test.json"
if os.path.exists(tp):
    d = json.load(open(tp, encoding="utf-8"))
    recs = d if isinstance(d, list) else d.get("records", d.get("frames", []))
    test_stems = {os.path.splitext(os.path.basename(str(r.get("rgb") or r.get("rgb_path") or "")))[0]
                  for r in recs if isinstance(r, dict)}
    test_stems.discard("")
    hk = set(kinds.keys())
    print(f"test.json 帧数={len(recs)}  test stem 数={len(test_stems)}")
    inter = hk & test_stems
    print(f"困难帧 ∩ test帧 = {len(inter)} / {len(hk)}")
    if len(inter) == len(hk):
        print("OK: 困难帧全部来自 test split（无跨 split 混入）")
    else:
        miss = list(hk - test_stems)[:10]
        print(f"[警告] 有 {len(hk)-len(inter)} 帧不在 test 中，示例: {miss}")
PY

echo
echo "===== D) 困难子集四个目录的文件数一致性 ====="
for d in images/test images_ir/test labels/test labels_ir/test; do
    n=$(ls "${ROOT}/uav_hard_test/${d}" 2>/dev/null | wc -l)
    echo "  ${d}: ${n}"
done

echo
echo "===== E) 抽查 3 个困难帧的标签内容（确认真值源口径） ====="
/opt/conda/bin/python - <<'PY'
import os, json
root = "/root/rivermind-data/uav_hard_test"
kinds = json.load(open(f"{root}/frame_kinds.json", encoding="utf-8"))
kinds = next(iter(kinds.values()))
for want in ("only_ir", "only_vis"):
    hits = [k for k, v in kinds.items() if v == want][:2]
    for stem in hits:
        rgb_l = f"{root}/labels/test/{stem}.txt"
        ir_l = f"{root}/labels_ir/test/{stem}.txt"
        def rd(p):
            if not os.path.exists(p): return "(缺文件)"
            t = open(p).read().strip()
            return f"{len(t.splitlines())} 行 | {t.splitlines()[0] if t else '空'}"
        print(f"[{want}] {stem}")
        print(f"    labels/    : {rd(rgb_l)}")
        print(f"    labels_ir/ : {rd(ir_l)}")
PY
