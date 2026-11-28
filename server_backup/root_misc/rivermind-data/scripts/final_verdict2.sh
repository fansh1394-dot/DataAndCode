#!/bin/bash
# final_verdict2.sh —— S3@71 轮的全量复核：块趋势 / 主张Δ分窗口 / 训练状态与ETA
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
L=/root/rivermind-data

echo "############ A) 训练状态与进度 ############"
echo "[watch 守护]"
for p in "$L"/.watch_S3.pid; do
  [ -f "$p" ] && echo "  pidfile: $(cat "$p")  alive=$(kill -0 $(cat "$p") 2>/dev/null && echo yes || echo no)"
done
echo "[训练进程数] $(pgrep -cf 'train_full.py' 2>/dev/null || echo 0)"
echo "[S3 权重文件]"
ls -l --time-style=+%F_%T "$ROOT"/ResTest/v2_S3_s0/weights/*.pt 2>/dev/null | tail -6
echo "[GPU]"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
echo "[磁盘]"
df -h /root/rivermind-data | tail -1
echo

echo "############ B) results.csv 行数与末轮时间 ############"
for tag in N0 S3; do
  f="$ROOT/ResTest/v2_${tag}_s0/results.csv"
  n=$(wc -l < "$f")
  echo "  $tag: $((n-1)) 轮"
done
echo

/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, os, sys, math
ROOT = sys.argv[1]
def load(tag):
    p = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f); return list(r.fieldnames), list(r)
C = {t: load(t) for t in ("N0", "S3")}
def series(tag, col):
    cols, rows = C[tag]
    if col not in cols: return []
    out=[]
    for row in rows:
        try: out.append(float(row[col]))
        except Exception: out.append(float("nan"))
    return out
def blockavg(s, a, b):
    v=[x for x in s[a-1:b] if not math.isnan(x)]
    return sum(v)/len(v) if v else float("nan")

TOP = "metrics/mAP50-95(B)"
print("############ C) 顶层 mAP50-95：五轮块均值 ############")
for tag in ("N0", "S3"):
    s = series(tag, TOP)
    print(f"  {tag} ({len(s)} 轮):")
    for a in range(1, len(s)+1, 5):
        b = min(a+4, len(s))
        print(f"     ep{a:>3}-{b:<3}: {blockavg(s,a,b):.5f}")
    print()

print("############ D) 关键：最后 20 轮的块增量（是否还在涨）############")
for tag in ("N0", "S3"):
    s = series(tag, TOP)
    n = len(s)
    if n < 15: continue
    last5 = blockavg(s, n-4, n); prev5 = blockavg(s, n-9, n-5)
    last10 = blockavg(s, n-9, n); prev10 = blockavg(s, n-19, n-10)
    print(f"  {tag}: 末5轮={last5:.5f} 前5轮={prev5:.5f} Δ5={last5-prev5:+.5f} | "
          f"末10轮={last10:.5f} 前10轮={prev10:.5f} Δ10={last10-prev10:+.5f}")
print()

print("############ E) 论文主张 Δ=fuse_ir/only_ir − ir/only_ir 分窗口均值 ############")
c_fi = "metrics/subset/fuse_ir/only_ir/metrics/recall(B)"
c_ir = "metrics/subset/ir/only_ir/metrics/recall(B)"
sa, sb = series("S3", c_fi), series("S3", c_ir)
n = min(len(sa), len(sb))
win = [(1,10),(11,20),(21,30),(31,40),(41,50),(51,60),(61,71)]
print(f"  {'窗口':<12} {'Δ均值':>9} {'正轮数/总':>10}")
for a,b in win:
    b = min(b, n)
    if a > n: continue
    ds = [sa[i]-sb[i] for i in range(a-1,b)]
    pos = sum(1 for d in ds if d>0)
    print(f"  ep{a:>2}-{b:<3}     {sum(ds)/len(ds):>+9.5f} {pos:>7}/{len(ds)}")
print()

print("############ F) 同轮次 ep71：N0 vs S3（可用列）############")
EP = 71
rows = [
    ("顶层 mAP50-95",      "metrics/mAP50-95(B)"),
    ("顶层 mAP50",         "metrics/mAP50(B)"),
    ("顶层 recall",        "metrics/recall(B)"),
    ("fuse  mAP50-95",     "metrics/fuse/metrics/mAP50-95(B)"),
    ("ir    mAP50-95",     "metrics/ir/metrics/mAP50-95(B)"),
    ("rgb   mAP50-95",     "metrics/rgb/metrics/mAP50-95(B)"),
    ("fuse_ir mAP50-95",   "metrics/fuse_ir/metrics/mAP50-95(B)"),
    ("only_ir recall(ir)", "metrics/subset/ir/only_ir/metrics/recall(B)"),
    ("only_ir rec(fuse_ir)","metrics/subset/fuse_ir/only_ir/metrics/recall(B)"),
]
print(f"  {'指标':<22} {'N0@71':>10} {'S3@71':>10} {'Δ':>10}")
for name, col in rows:
    a = series("N0", col); b = series("S3", col)
    va = a[EP-1] if len(a)>=EP else float('nan')
    vb = b[EP-1] if len(b)>=EP else float('nan')
    d  = (vb-va) if not (math.isnan(va) or math.isnan(vb)) else float('nan')
    fa = "  nan  " if math.isnan(va) else f"{va:.5f}"
    fb = "  nan  " if math.isnan(vb) else f"{vb:.5f}"
    fd = "  nan  " if math.isnan(d)  else f"{d:+.5f}"
    print(f"  {name:<22} {fa:>10} {fb:>10} {fd:>10}")
PY
echo
echo "############ G) 困难子集评测产物（守护是否已触发）############"
ls -l --time-style=+%F_%T "$ROOT"/ResTest/v2_S3_s0/hard_eval_*.json 2>/dev/null || echo "  (尚无 hard_eval_*.json —— 守护待训完触发)"
ls -l --time-style=+%F_%T "$L"/logs/hard_compare_N0_S3.txt 2>/dev/null || echo "  (尚无 hard_compare_N0_S3.txt)"
