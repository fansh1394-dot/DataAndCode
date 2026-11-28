#!/bin/bash
# 判定顶层 metrics/mAP50-95(B) 的聚合口径：
#   A. 数值反推：顶层值 == 哪个分支？还是多分支平均？
#   B. 代码取证：dual_val.py 里 self.metrics / results_dict 的构造
set -u

SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }

/opt/conda/bin/python - <<'PY'
import csv

R = "/root/rivermind-data/MutilModel_3485988898/ResTest"
CSV = {"N0": f"{R}/v2_N0_s0/results.csv", "S3": f"{R}/v2_S3_s0/results.csv"}

def load(p):
    with open(p) as f:
        rd = csv.DictReader(f)
        return [{k.strip(): (v.strip() if v is not None else "") for k, v in r.items()} for r in rd]

def fv(row, col):
    try:
        return float(row[col])
    except Exception:
        return None

print("=" * 78)
print("A. 顶层指标 vs 各分支指标（数值反推聚合口径）")
print("=" * 78)

for tag, p in CSV.items():
    rows = load(p)
    print("\n----- %s  (%s) 行数=%d -----" % (tag, p, len(rows)))
    branches = ["rgb", "ir", "fuse"]
    if "metrics/fuse_ir/metrics/mAP50-95(B)" in rows[0]:
        branches.append("fuse_ir")
    top = "metrics/mAP50-95(B)"
    cols = ["metrics/%s/metrics/mAP50-95(B)" % b for b in branches]
    print("  branches present: %s" % ",".join(branches))
    hdr = "%4s | %12s | " % ("ep", "top") + " ".join("%10s" % b for b in branches) + " | %10s %10s %10s" % ("mean", "max", "min")
    print(hdr)
    for r in rows:
        e = int(float(r["epoch"]))
        if e not in (1, 5, 10, 15, 20, 24, 26, 27):
            continue
        vtop = fv(r, top)
        vs = [fv(r, c) for c in cols]
        ok = [v for v in vs if v is not None]
        mean = sum(ok) / len(ok) if ok else None
        mx = max(ok) if ok else None
        mn = min(ok) if ok else None
        s = "%4d | " % e + ("%12.4f" % vtop if vtop is not None else "%12s" % "--") + " | "
        s += " ".join(("%10.4f" % v if v is not None else "%10s" % "--") for v in vs)
        s += " | " + " ".join(("%10.4f" % v if v is not None else "%10s" % "--") for v in (mean, mx, mn))
        mark = []
        if vtop is not None:
            for b, v in zip(branches, vs):
                if v is not None and abs(v - vtop) < 5e-5:
                    mark.append(b)
            if mean is not None and abs(mean - vtop) < 5e-5:
                mark.append("mean")
            if mx is not None and abs(mx - vtop) < 5e-5:
                mark.append("max")
            if mn is not None and abs(mn - vtop) < 5e-5:
                mark.append("min")
        s += "   <= " + ",".join(mark)
        print(s)

print()
print("=" * 78)
print("A2. 顶层 mAP50 / recall / precision 同类反推（S3 ep27）")
print("=" * 78)
rows = load(CSV["S3"])
r27 = [r for r in rows if int(float(r["epoch"])) == 27][0]
for metric in ["mAP50-95(B)", "mAP50(B)", "recall(B)", "precision(B)"]:
    top = "metrics/%s" % metric
    vtop = fv(r27, top)
    parts = []
    ok = []
    for b in ["rgb", "ir", "fuse", "fuse_ir"]:
        v = fv(r27, "metrics/%s/metrics/%s" % (b, metric))
        parts.append("%s=%s" % (b, "%.4f" % v if v is not None else "--"))
        if v is not None:
            ok.append(v)
    mean = sum(ok) / len(ok) if ok else float("nan")
    tops = "%.4f" % vtop if vtop is not None else "--"
    print("  %14s: top=%-8s | %s  mean%d=%.4f" % (metric, tops, "  ".join(parts), len(ok), mean))

print()
print("=" * 78)
print("A3. fitness 反推（fitness = 0.1*mAP50 + 0.9*mAP50-95）")
print("=" * 78)
for tag, p in CSV.items():
    rows = load(p)
    last = int(float(rows[-1]["epoch"]))
    r = [x for x in rows if int(float(x["epoch"])) == last][0]
    print("  --- %s ep%d ---" % (tag, last))
    for b in ["rgb", "ir", "fuse", "fuse_ir"]:
        fit = fv(r, "metrics/%s/fitness" % b)
        if fit is None:
            continue
        m50 = fv(r, "metrics/%s/metrics/mAP50(B)" % b)
        m5095 = fv(r, "metrics/%s/metrics/mAP50-95(B)" % b)
        calc = 0.1 * m50 + 0.9 * m5095
        print("     %-8s fitness=%.6f  0.1*mAP50+0.9*mAP50-95=%.6f  diff=%.2e" % (b, fit, calc, fit - calc))
    # 顶层有没有独立 fitness 列
    topfit = fv(r, "fitness")
    print("     top-level 'fitness' col = %s" % ("%.6f" % topfit if topfit is not None else "N/A"))
PY

echo
SEP
echo "B. dual_val.py 聚合逻辑取证"
SEP
DV=/root/rivermind-data/MutilModel_3485988898/ultralytics/nn/mm/dual_val.py
echo "--- 文件行数 ---"
wc -l "$DV"

echo
echo "--- B1. self.metrics 相关赋值/使用 ---"
grep -n "self\.metrics" "$DV"

echo
echo "--- B2. results_dict / 顶层键构造 ---"
grep -n "results_dict\|save_metrics\|summary\|mean_results\|\"metrics\"\|'metrics'" "$DV" | head -60

echo
echo "--- B3. fusion_gain 计算 ---"
grep -n "fusion_gain" "$DV" | head -30

echo
echo "--- B4. 分支选择：哪个分支写进顶层 ---"
grep -n "primary\|main_branch\|ref_branch\|top_level\|overall\|update_metrics\|def .*metrics" "$DV" | head -60

echo
echo "REMOTE_DONE"
