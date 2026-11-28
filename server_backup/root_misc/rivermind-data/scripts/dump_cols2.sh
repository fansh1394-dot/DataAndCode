#!/bin/bash
# dump_cols2.sh —— 精确列出 N0/S3 top-level 分支列名，找到正确的列名模板
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, os, sys
ROOT = sys.argv[1]
for tag in ("N0", "S3"):
    p = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        cols = next(csv.reader(f))
    print(f"===== {tag} 共 {len(cols)} 列 =====")
    for i, c in enumerate(cols):
        print(f"  [{i:>2}] {c}")
    print()
PY
