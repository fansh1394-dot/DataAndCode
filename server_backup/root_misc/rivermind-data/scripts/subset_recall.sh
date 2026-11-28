#!/bin/bash
# subset_recall.sh —— 抓 only_ir 子集的 recall / mAP50（论文主张的困难场景召回）
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, os, sys
ROOT = sys.argv[1]
def load(tag):
    p = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    if not os.path.exists(p): return [], []
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        cols = r.fieldnames
        rows = list(r)
    return cols, rows

for tag in ("N0", "S3"):
    cols, rows = load(tag)
    print(f"=== {tag}  results.csv: {len(rows)} 行 x {len(cols)} 列 ===")
    sub = [c for c in cols if "subset" in c.lower() or "only" in c.lower()]
    print(f"  含 subset/only 的列（{len(sub)} 个）:")
    for c in sub:
        print("    ", c)
    print()

needles = ["recall", "mAP50"]
print("############ only_ir 子集 关键列对比 ############")
data = {}
for tag in ("N0", "S3"):
    cols, rows = load(tag)
    data[tag] = (cols, rows)

def get(tag, col, ep):
    cols, rows = data[tag]
    if col not in cols or ep > len(rows): return float("nan")
    v = rows[ep-1].get(col, "")
    try: return float(v)
    except Exception: return float("nan")

# 先打印双方所有 subset 列名以确定准确列名
for tag in ("N0", "S3"):
    cols, _ = data[tag]
    print(f"[{tag}] subset 列:")
    for c in cols:
        if "subset" in c:
            print("   ", c)
print()

# 猜测列名并做对比
cand = [c for c in data["S3"][0] if "subset" in c and "only_ir" in c]
print("S3 only_ir 相关列:", cand)
print()
for c in cand:
    print(f"--- {c} ---")
    line = []
    for ep in (1, 5, 10, 20, 30, 38, 40, 41):
        a, b = get("N0", c, ep), get("S3", c, ep)
        s = f"ep{ep}: N0={a:.5f} S3={b:.5f}"
        if a == a and b == b: s += f" Δ={b-a:+.5f}"
        line.append(s)
    for s in line: print("   ", s)
    # 全期峰值
    n0s = [get("N0", c, e) for e in range(1, len(data["N0"][1])+1)]
    s3s = [get("S3", c, e) for e in range(1, len(data["S3"][1])+1)]
    if n0s and s3s:
        n0pk, s3pk = max(n0s), max(s3s)
        print(f"    N0 峰值={n0pk:.5f}@ep{n0s.index(n0pk)+1} 末值={n0s[-1]:.5f}")
        print(f"    S3 峰值={s3pk:.5f}@ep{s3s.index(s3pk)+1} 末值={s3s[-1]:.5f}  Δ峰值={s3pk-n0pk:+.5f}")
    print()
PY
