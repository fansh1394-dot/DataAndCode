#!/bin/bash
# 同口径对比 N0 / S3 在困难子集上的结果。
# 为什么要单独跑：eval_hard_subset.py 的 JSON 只落盘了全集的 precision/recall，
# 分组(only_ir/only_vis)的 precision/recall 只在日志表格里，必须回读日志才能补齐。
set -u
ROOT=/root/rivermind-data
L="${ROOT}/logs"

echo "########## A) N0 日志里的三张表（原样） ##########"
N0LOG=$(ls -t "${L}"/eval_hard_N0_*.log 2>/dev/null | head -1)
echo "N0LOG=${N0LOG}"
tr '\r' '\n' < "$N0LOG" 2>/dev/null | sed -n '/困难子集 · 全集/,/^报数口径提醒/p'

echo
echo "########## B) S3 日志里的三张表（原样） ##########"
S3LOG=$(ls -t "${L}"/eval_hard_S3mid_*.log 2>/dev/null | head -1)
echo "S3LOG=${S3LOG}"
tr '\r' '\n' < "$S3LOG" 2>/dev/null | sed -n '/困难子集 · 全集/,/^报数口径提醒/p'

echo
echo "########## C) 关键对比：S3 的 fuse_ir vs ir（核心主张看这一行） ##########"
/opt/conda/bin/python - <<'PY'
import json, re, os
L = "/root/rivermind-data/logs"

def load(tag):
    p = f"{L}/hard_eval_{tag}.json"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

n0, s3 = load("N0"), load("S3mid")
print("N0 json:", "OK" if n0 else "MISSING", " | S3mid json:", "OK" if s3 else "MISSING")

def row(d, scope, br):
    if d is None:
        return float("nan")
    if scope == "ALL":
        return d["branch_map50_95_ALL"].get(br, float("nan"))
    return d["branch_map50_95_by_group"][scope].get(br, float("nan"))

print()
print("=== 全集(1036 帧) mAP50-95 ===")
print(f"{'分支':<10}{'N0':>10}{'S3(ep23)':>12}{'S3-N0':>10}")
for br in ("rgb", "ir", "fuse", "fuse_ir"):
    a, b = row(n0, "ALL", br), row(s3, "ALL", br)
    d = "  —" if (a != a or b != b) else f"{b-a:+.5f}"
    fa = "  —" if a != a else f"{a:.5f}"
    fb = "  —" if b != b else f"{b:.5f}"
    print(f"{br:<10}{fa:>10}{fb:>12}{d:>10}")

print()
print("=== 分组A 仅IR可见(967 帧) mAP50-95 ===")
print(f"{'分支':<10}{'N0':>10}{'S3(ep23)':>12}{'S3-N0':>10}")
for br in ("rgb", "ir", "fuse", "fuse_ir"):
    a, b = row(n0, "only_ir", br), row(s3, "only_ir", br)
    d = "  —" if (a != a or b != b) else f"{b-a:+.5f}"
    fa = "  —" if a != a else f"{a:.5f}"
    fb = "  —" if b != b else f"{b:.5f}"
    print(f"{br:<10}{fa:>10}{fb:>12}{d:>10}")

print()
print("=== 分组B 仅RGB可见(69 帧) mAP50-95 ===")
print(f"{'分支':<10}{'N0':>10}{'S3(ep23)':>12}{'S3-N0':>10}")
for br in ("rgb", "ir", "fuse", "fuse_ir"):
    a, b = row(n0, "only_vis", br), row(s3, "only_vis", br)
    d = "  —" if (a != a or b != b) else f"{b-a:+.5f}"
    fa = "  —" if a != a else f"{a:.5f}"
    fb = "  —" if b != b else f"{b:.5f}"
    print(f"{br:<10}{fa:>10}{fb:>12}{d:>10}")

print()
print("=== S3 内部：fuse_ir 相对 ir 的增减（核心主张口径） ===")
if s3:
    for scope, label in (("ALL", "全集(1036)"), ("only_ir", "分组A 仅IR(967)"), ("only_vis", "分组B 仅RGB(69)")):
        fi = row(s3, scope, "fuse_ir"); ir = row(s3, scope, "ir")
        print(f"  {label:<16} fuse_ir={fi:.5f}  ir={ir:.5f}  Δ={fi-ir:+.5f}")
PY

echo
echo "########## D) 从日志抓分组 precision/recall（JSON 未落盘这部分） ##########"
/opt/conda/bin/python - <<'PY'
import re, os, glob
L = "/root/rivermind-data/logs"

def parse(fn):
    if not fn or not os.path.exists(fn):
        return {}
    txt = open(fn, encoding="utf-8", errors="ignore").read().replace("\r", "\n")
    # 按小节切
    blocks = re.split(r"={20,}\n", txt)
    out, cur = {}, None
    for b in blocks:
        head = b.strip().split("\n")[0] if b.strip() else ""
        if head.startswith("困难子集 · 全集"):
            cur = "ALL"
        elif head.startswith("分组 A"):
            cur = "only_ir"
        elif head.startswith("分组 B"):
            cur = "only_vis"
        elif head.startswith("分支") or head.startswith("---"):
            continue
        else:
            if cur and head.startswith(("rgb", "ir", "fuse")):
                parts = head.split()
                if len(parts) >= 5:
                    out.setdefault(cur, {})[parts[0]] = {
                        "map": float(parts[1]), "map50": float(parts[2]),
                        "prec": float(parts[3]), "rec": float(parts[4])}
            continue
        # 表格体在该 block 内
        for line in b.split("\n"):
            line = line.strip()
            for br in ("rgb", "ir", "fuse", "fuse_ir"):
                if line.startswith(br + " ") or re.match(rf"^{br}\s+\d", line):
                    p = line.split()
                    if len(p) >= 5 and p[0] == br:
                        out.setdefault(cur, {})[br] = {
                            "map": float(p[1]), "map50": float(p[2]),
                            "prec": float(p[3]), "rec": float(p[4])}
    return out

def newest(tag):
    fs = sorted(glob.glob(f"{L}/eval_hard_{tag}_*.log"), key=os.path.getmtime)
    return fs[-1] if fs else None

n0 = parse(newest("N0"))
s3 = parse(newest("S3mid"))

print(f"{'范围':<10}{'分支':<9}{'指标':<8}{'N0':>10}{'S3(ep23)':>12}{'差值':>10}")
print("-" * 62)
for scope, label in (("ALL", "全集"), ("only_ir", "A-仅IR"), ("only_vis", "B-仅RGB")):
    for br in ("rgb", "ir", "fuse", "fuse_ir"):
        for mk, mn in (("map", "mAP50-95"), ("rec", "recall"), ("prec", "precision")):
            a = n0.get(scope, {}).get(br, {}).get(mk)
            b = s3.get(scope, {}).get(br, {}).get(mk)
            fa = "—" if a is None else f"{a:.5f}"
            fb = "—" if b is None else f"{b:.5f}"
            dd = "—" if (a is None or b is None) else f"{b-a:+.5f}"
            print(f"{label:<10}{br:<9}{mn:<8}{fa:>10}{fb:>12}{dd:>10}")
    print("-" * 62)

print()
print("=== 核心主张（困难场景召回率）逐帧核对 ===")
for scope, label in (("ALL", "全集(1036)"), ("only_ir", "A-仅IR(967)"), ("only_vis", "B-仅RGB(69)")):
    ri = s3.get(scope, {}).get("ir", {}).get("rec")
    rf = s3.get(scope, {}).get("fuse_ir", {}).get("rec")
    rfuse = s3.get(scope, {}).get("fuse", {}).get("rec")
    if ri is not None and rf is not None:
        print(f"  {label:<14} recall: ir={ri:.5f}  fuse_ir={rf:.5f}  fuse={rfuse if rfuse is None else round(rfuse,5)}"
              f"   fuse_ir-ir={rf-ri:+.5f}  {'✔ 提升' if rf>ri else '✘ 未提升'}")
PY
