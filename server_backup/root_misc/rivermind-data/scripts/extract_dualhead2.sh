#!/bin/bash
# extract_dualhead2.sh —— 修正版
# 修正点：
#   1) 排除 "DualHeadDetectionValidator: 分模态评测分支 = [...]" 这类配置行（上一版把它们混进了指标列表，导致行错位）
#   2) 不再用「前100=N0/后40=S3」的位置切分，改为按分支键区分：
#      含 fuse_ir 的必为 S3（4 分支），否则为 N0（3 分支）
#   3) 与 results.csv 的 fuse 序列做逐位交叉验证，确认轮次对齐
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
ML=$(ls -t /root/rivermind-data/logs/matrix_v2main_*.log | head -1)
echo "日志: $ML  ($(wc -c < "$ML") bytes)"
echo

/opt/conda/bin/python - "$ML" "$ROOT" <<'PY'
import re, sys, csv, glob, os

ML, ROOT = sys.argv[1], sys.argv[2]
raw = open(ML, encoding="utf-8", errors="ignore").read()
lines = re.split(r"[\r\n]+", raw)

def kv(line):
    if ":" not in line:
        return {}
    body = line.split(":", 1)[1]
    out = {}
    for tok in re.split(r"\s+", body.strip()):
        if "=" in tok:
            k, _, v = tok.partition("=")
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out

modal_n0, modal_s3, hard_n0, hard_s3 = [], [], [], []
for ln in lines:
    if "DualHead" not in ln:
        continue
    if "分模态评测分支" in ln:          # 配置行，排除
        continue
    if "mAP" not in ln:                 # 只保留指标行
        continue
    if "分模态" in ln:
        m = kv(ln)
        if m:
            (modal_s3 if "fuse_ir" in m else modal_n0).append(m)
    elif "困难子集" in ln:
        h = kv(ln)
        if h:
            (hard_s3 if "fuse_ir/only_ir" in h else hard_n0).append(h)

print("=== 按分支键分类后的行数 ===")
print(f"  分模态指标行 : N0(3分支)={len(modal_n0)}   S3(4分支)={len(modal_s3)}")
print(f"  困难子集指标行: N0(3分支)={len(hard_n0)}   S3(4分支)={len(hard_s3)}")
print()

def read_csv(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        col = None
        for c in r.fieldnames:
            if c == "metrics/mAP50-95(B)":
                col = c
                break
        if col is None:
            return []
        vals = []
        for row in r:
            try:
                vals.append(float(row[col]))
            except Exception:
                vals.append(float("nan"))
        return vals

globs = sorted(glob.glob(os.path.join(ROOT, "ResTest", "v2_*", "**", "results.csv"), recursive=True))
print("=== 找到的 results.csv ===")
for g in globs:
    print("  ", g)
csv_map = {}
for g in globs:
    tag = "S3" if "v2_S3" in g else ("N0" if "v2_N0" in g else None)
    if tag and tag not in csv_map:
        csv_map[tag] = read_csv(g)
for tag in ("N0", "S3"):
    v = csv_map.get(tag, [])
    print(f"  {tag}: {len(v)} 轮" + (f"  首={v[0]:.5f} 末={v[-1]:.5f}" if v else ""))
print()

def xcheck(tag, modal, csvv):
    n = min(len(modal), len(csvv))
    if n == 0:
        print(f"[{tag}] 无法交叉验证（modal={len(modal)} csv={len(csvv)}）")
        return
    bad = []
    for i in range(n):
        a = modal[i].get("fuse", float("nan"))
        b = csvv[i]
        if not (abs(a - b) < 1e-4):
            bad.append((i + 1, a, b))
    print(f"[{tag}] 交叉验证 前{n}轮：不一致 {len(bad)} 处")
    if bad:
        for ep, a, b in bad[:8]:
            print(f"    ep{ep}: 日志fuse={a:.5f}  csv={b:.5f}")
    if len(modal) != len(csvv):
        print(f"    注意行数差：日志 {len(modal)} vs csv {len(csvv)}")

print("=== 交叉验证（日志 DualHead 的 fuse 分支 vs results.csv 顶层 mAP50-95）===")
xcheck("N0", modal_n0, csv_map.get("N0", []))
xcheck("S3", modal_s3, csv_map.get("S3", []))
print()

print("=== S3 逐轮（4 分支指标行，按日志顺序 = 训练轮次顺序）===")
print(f"{'ep':>3} | {'rgb':>8} {'ir':>8} {'fuse':>8} {'fuse_ir':>8} | "
      f"{'ir/oi':>8} {'fir/oi':>8} {'Δ':>9} {'fuse/b':>8}")
print("-" * 96)
nh = len(hard_s3)
for i, m in enumerate(modal_s3):
    h = hard_s3[i] if i < nh else {}
    d = h.get("fuse_ir/only_ir", float("nan")) - h.get("ir/only_ir", float("nan"))
    print(f"{i+1:>3} | {m.get('rgb',float('nan')):>8.5f} {m.get('ir',float('nan')):>8.5f} "
          f"{m.get('fuse',float('nan')):>8.5f} {m.get('fuse_ir',float('nan')):>8.5f} | "
          f"{h.get('ir/only_ir',float('nan')):>8.5f} {h.get('fuse_ir/only_ir',float('nan')):>8.5f} "
          f"{d:>+9.5f} {h.get('fuse/both',float('nan')):>8.5f}")
print()

print("=== N0 逐轮对照（3 分支）===")
print(f"{'ep':>3} | {'rgb':>8} {'ir':>8} {'fuse':>8} | {'ir/oi':>8} {'fuse/b':>8} {'ir/b':>8}")
print("-" * 70)
nh0 = len(hard_n0)
for i, m in enumerate(modal_n0):
    h = hard_n0[i] if i < nh0 else {}
    print(f"{i+1:>3} | {m.get('rgb',float('nan')):>8.5f} {m.get('ir',float('nan')):>8.5f} "
          f"{m.get('fuse',float('nan')):>8.5f} | {h.get('ir/only_ir',float('nan')):>8.5f} "
          f"{h.get('fuse/both',float('nan')):>8.5f} {h.get('ir/both',float('nan')):>8.5f}")
print()

print("=== 核心主张 Δ = fuse_ir/only_ir − ir/only_ir（S3，逐轮）===")
for i in range(nh):
    d = hard_s3[i].get("fuse_ir/only_ir", float("nan")) - hard_s3[i].get("ir/only_ir", float("nan"))
    print(f"  ep{i+1:>3}: ir/only_ir={hard_s3[i].get('ir/only_ir',float('nan')):.5f}  "
          f"fuse_ir/only_ir={hard_s3[i].get('fuse_ir/only_ir',float('nan')):.5f}  Δ={d:+.5f}")
PY
