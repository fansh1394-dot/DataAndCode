#!/bin/bash
# 从矩阵日志提取逐轮 DualHead 分模态/困难子集表，重点取 fuse_ir 分支（论文主张分支）。
set -u
ML=$(ls -t /root/rivermind-data/logs/matrix_v2main_*.log | head -1)
echo "日志: $ML  ($(wc -c < "$ML") bytes)"
echo

/opt/conda/bin/python - "$ML" <<'PY'
import re, sys
from collections import Counter

ML = sys.argv[1]
raw = open(ML, encoding="utf-8", errors="ignore").read()
lines = re.split(r"[\r\n]+", raw)
dh = [ln.strip() for ln in lines if "DualHead" in ln]
print("=== DualHead 行总数:", len(dh), "===")
print()

c = Counter()
for ln in dh:
    head = re.sub(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", "NUM", ln)
    head = re.sub(r"\s+", " ", head).strip()
    c[head] += 1
print("=== 变体（标签，出现次数）===")
for k, v in c.most_common():
    print(f"  [{v:>3}] {k[:180]}")
print()

def kv(line):
    """'DualHead xxx: a=1 b=2' -> {a:1, b:2}"""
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

# 按出现顺序分组：分模态 / 困难子集
modal, hard = [], []
for ln in dh:
    if "分模态" in ln:
        modal.append(kv(ln))
    elif "困难子集" in ln:
        hard.append(kv(ln))

print(f"分模态行 {len(modal)} 条；困难子集行 {len(hard)} 条")
print("→ 前 100 对为 N0，后 40 对为 S3（矩阵顺序执行）")
print()

n0m, s3m = modal[:100], modal[100:]
n0h, s3h = hard[:100], hard[100:]
print(f"N0: 分模态 {len(n0m)} 困难子集 {len(n0h)}")
print(f"S3: 分模态 {len(s3m)} 困难子集 {len(s3h)}")
print()

def show(name, modal_l, hard_l, epochs):
    print(f"=== {name} 逐轮（总 mAP50-95 各分支 + 困难子集关键组）===")
    keys = ["rgb", "ir", "fuse", "fuse_ir"]
    print(f"{'ep':>3} | " + " ".join(f"{k:>8}" for k in keys) + " | "
          + f"{'g_rgb':>8} {'g_ir':>8} | {'ir/oi':>8} {'fir/oi':>8} {'fuse/b':>8}")
    print("-" * 100)
    prev = None
    for i, ep in enumerate(epochs):
        if i >= len(modal_l) or i >= len(hard_l):
            break
        m, h = modal_l[i], hard_l[i]
        row = " ".join(f"{m.get(k, float('nan')):>8.5f}" for k in keys)
        g_rgb = m.get("fuse", 0) - m.get("rgb", 0)
        g_ir = m.get("fuse", 0) - m.get("ir", 0)
        print(f"{ep:>3} | {row} | {g_rgb:>8.5f} {g_ir:>8.5f} | "
              f"{h.get('ir/only_ir', float('nan')):>8.5f} "
              f"{h.get('fuse_ir/only_ir', float('nan')):>8.5f} "
              f"{h.get('fuse/both', float('nan')):>8.5f}")
    print()

show("N0", n0m, n0h, list(range(1, 41)))
show("S3", s3m, s3h, list(range(1, 41)))

print("=== 核心主张：fuse_ir/only_ir − ir/only_ir （S3，逐轮）===")
for i in range(len(s3h)):
    d = s3h[i].get("fuse_ir/only_ir", float("nan")) - s3h[i].get("ir/only_ir", float("nan"))
    if i % 4 == 0 or i >= len(s3h) - 5:
        print(f"  ep{i+1:>3}: ir/only_ir={s3h[i].get('ir/only_ir', float('nan')):.5f}  "
              f"fuse_ir/only_ir={s3h[i].get('fuse_ir/only_ir', float('nan')):.5f}  Δ={d:+.5f}")

print()
print("=== N0 对照：无 fuse_ir 分支，用 fuse/both − ir/both 看融合增益 ===")
for i in range(0, 40, 4):
    if i < len(n0h):
        print(f"  ep{i+1:>3}: ir/both={n0h[i].get('ir/both', float('nan')):.5f}  "
              f"fuse/both={n0h[i].get('fuse/both', float('nan')):.5f}")
PY
