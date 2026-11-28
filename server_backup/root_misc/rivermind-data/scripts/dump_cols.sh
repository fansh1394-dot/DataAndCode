#!/bin/bash
# 同轮次对齐对比：N0 与 S3 在相同 epoch 上的指标，判断 S3 是否真的落后。
set -u
/opt/conda/bin/python - <<'PY'
import csv, os

R = "/root/rivermind-data/MutilModel_3485988898/ResTest"

def load(name):
    p = f"{R}/{name}/results.csv"
    if not os.path.exists(p):
        return None, p
    with open(p) as f:
        rd = csv.DictReader(f)
        cols = [c.strip() for c in rd.fieldnames]
        rows = []
        for r in rd:
            rows.append({k.strip(): v.strip() for k, v in r.items()})
    return (cols, rows), p

for nm in ("v2_N0_s0", "v2_S3_s0"):
    (res, p) = load(nm)
    if res is None:
        print(f"[{nm}] 缺失: {p}"); continue
    cols, rows = res
    print(f"===== {nm}  行数={len(rows)}  列数={len(cols)} =====")
    for i, c in enumerate(cols):
        print(f"   [{i:>2}] {c}")
    print()
PY
