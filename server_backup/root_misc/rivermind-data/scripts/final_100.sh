#!/bin/bash
# final_100.sh —— 100v100 终局判定
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
echo "########## 1) 守护产物：watch_S3_summary.txt ##########"
cat /root/rivermind-data/logs/watch_S3_summary.txt 2>/dev/null
echo
echo "########## 2) 守护产物：hard_compare_N0_S3.txt ##########"
cat /root/rivermind-data/logs/hard_compare_N0_S3.txt 2>/dev/null
echo
/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, os, sys, math
ROOT = sys.argv[1]
def load(tag):
    p = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f); return list(r.fieldnames), list(r)
C = {t: load(t) for t in ("N0","S3")}
def series(tag, col):
    cols, rows = C[tag]
    if col not in cols: return []
    out=[]
    for row in rows:
        try: out.append(float(row[col]))
        except Exception: out.append(float("nan"))
    return out
def at(tag, col, ep):
    s = series(tag, col); return s[ep-1] if 1<=ep<=len(s) else float("nan")
def blk(s,a,b):
    v=[x for x in s[a-1:b] if not math.isnan(x)]; return sum(v)/len(v) if v else float("nan")
def f(x): return "  nan  " if (x is None or (isinstance(x,float) and math.isnan(x))) else f"{x:.5f}"

print("########## 3) 顶层总指标 末10轮块均值 / 最优 ##########")
for m in ("mAP50-95(B)","mAP50(B)","recall(B)","precision(B)"):
    col=f"metrics/{m}"
    sa,sb=series("N0",col),series("S3",col)
    if not sa or not sb: continue
    a10,b10=blk(sa,91,100),blk(sb,91,100)
    print(f"  {m:<12} 末10轮: N0={a10:.5f} S3={b10:.5f} Δ={b10-a10:+.5f} | "
          f"N0最优={max(sa):.5f}@ep{sa.index(max(sa))+1}  S3最优={max(sb):.5f}@ep{sb.index(max(sb))+1}")
print()

print("########## 4) 四分支 mAP50-95 ##########")
print(f"  {'分支':<9} {'N0末10轮':>10} {'S3末10轮':>10} {'Δ':>9}   {'N0峰':>12} {'S3峰':>12}")
for br in ("rgb","ir","fuse","fuse_ir"):
    col=f"metrics/{br}/metrics/mAP50-95(B)"
    sa,sb=series("N0",col),series("S3",col)
    if not sa and not sb: continue
    pk=lambda s:"无" if not s else f"{max(s):.5f}@{s.index(max(s))+1}"
    va=blk(sa,91,len(sa)) if sa else float('nan')
    vb=blk(sb,91,len(sb)) if sb else float('nan')
    d=(vb-va) if not(math.isnan(va) or math.isnan(vb)) else float('nan')
    print(f"  {br:<9} {f(va):>10} {f(vb):>10} {f(d):>9}   {pk(sa):>12} {pk(sb):>12}")
print()

print("########## 5) 困难子集 uav_hard_test：mAP50-95 / recall ##########")
SUBS=["rgb/both","rgb/only_rgb","ir/both","ir/only_ir","fuse/both","fuse/only_rgb","fuse_ir/both","fuse_ir/only_ir"]
for MET in ("mAP50-95(B)","recall(B)","mAP50(B)"):
    print(f"  ---- {MET} ----")
    print(f"    {'子集':<20} {'N0末10轮':>10} {'S3末10轮':>10} {'Δ':>9}   {'N0峰':>11} {'S3峰':>11}")
    for g in SUBS:
        col=f"metrics/subset/{g}/metrics/{MET}"
        sa,sb=series("N0",col),series("S3",col)
        if not sa and not sb: continue
        pk=lambda s:"无" if not s else f"{max(s):.5f}@{s.index(max(s))+1}"
        va=blk(sa,91,len(sa)) if sa else float('nan')
        vb=blk(sb,91,len(sb)) if sb else float('nan')
        d=(vb-va) if not(math.isnan(va) or math.isnan(vb)) else float('nan')
        print(f"    {g:<20} {f(va):>10} {f(vb):>10} {f(d):>9}   {pk(sa):>11} {pk(sb):>11}")
    print()

print("########## 6) 主张 Δ=fuse_ir/only_ir − ir/only_ir（S3 分窗口）##########")
cfi="metrics/subset/fuse_ir/only_ir/metrics/recall(B)"
cir="metrics/subset/ir/only_ir/metrics/recall(B)"
sa,sb=series("S3",cfi),series("S3",cir)
n=min(len(sa),len(sb))
print(f"  {'窗口':<12} {'Δ均值':>9} {'正轮/总':>9}")
for a in range(1,n+1,10):
    b=min(a+9,n)
    ds=[sa[i]-sb[i] for i in range(a-1,b)]
    pos=sum(1 for d in ds if d>0)
    print(f"  ep{a:>2}-{b:<3}   {sum(ds)/len(ds):>+9.5f} {pos:>6}/{len(ds)}")
print(f"  末10轮(91-100) Δ均值 = {sum(sa[i]-sb[i] for i in range(90,n))/max(1,n-90):+.5f}")
print(f"  ir 末值={sb[-1]:.5f}   fuse_ir 末值={sa[-1]:.5f}")
print()

print("########## 7) 融合增益列（100 轮）##########")
for col in ("metrics/fusion_gain_over_rgb","metrics/fusion_gain_over_ir"):
    print(f"  ### {col}")
    for tag in ("N0","S3"):
        s=series(tag,col)
        if not s: print(f"    {tag:<3} (无)"); continue
        print(f"    {tag:<3} 末10轮={blk(s,91,len(s)):+.5f}  末值={s[-1]:+.5f}  峰值={max(s):+.5f}@ep{s.index(max(s))+1}")
    print()

print("########## 8) 同轮次 ep100 快照 ##########")
rows=[("顶层 mAP50-95","metrics/mAP50-95(B)"),("顶层 mAP50","metrics/mAP50(B)"),
      ("顶层 recall","metrics/recall(B)"),("fuse mAP50-95","metrics/fuse/metrics/mAP50-95(B)"),
      ("ir mAP50-95","metrics/ir/metrics/mAP50-95(B)"),("rgb mAP50-95","metrics/rgb/metrics/mAP50-95(B)"),
      ("fuse_ir mAP50-95","metrics/fuse_ir/metrics/mAP50-95(B)"),
      ("only_ir rec(ir)","metrics/subset/ir/only_ir/metrics/recall(B)"),
      ("only_ir rec(fuse_ir)","metrics/subset/fuse_ir/only_ir/metrics/recall(B)")]
print(f"  {'指标':<22} {'N0@100':>10} {'S3@100':>10} {'Δ':>10}")
for name,col in rows:
    a,b=at("N0",col,100),at("S3",col,100)
    d=(b-a) if not(math.isnan(a) or math.isnan(b)) else float('nan')
    print(f"  {name:<22} {f(a):>10} {f(b):>10} {f(d):>10}")
PY
