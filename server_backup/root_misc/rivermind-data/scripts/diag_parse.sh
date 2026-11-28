#!/bin/bash
# 定位 D 节解析为何返回空：逐步打印 re.split 的分块与 cur 状态。
set -u
S=/root/rivermind-data/scripts
L=/root/rivermind-data/logs

echo "########## 0) 先用旧脚本 compare_hard.sh 的 D 节逻辑试一次 ##########"
bash "$S/compare_hard.sh" 2>&1 | sed -n '/D) 从日志抓分组/,$p' | head -25

echo
echo "########## 1) 分块诊断 ##########"
/opt/conda/bin/python - <<'PY'
import re, glob, os
L = "/root/rivermind-data/logs"
fn = sorted(glob.glob(f"{L}/eval_hard_N0_*.log"), key=os.path.getmtime)[-1]
print("  file:", fn, os.path.getsize(fn), "bytes")
txt = open(fn, encoding="utf-8", errors="ignore").read().replace("\r", "\n")
print("  len(txt):", len(txt))
print("  count of '困难子集 · 全集':", txt.count("困难子集 · 全集"))
print("  count of '分组 A':", txt.count("分组 A"))
print("  count of '分组 B':", txt.count("分组 B"))

# 分隔线到底长什么样
for m in re.finditer(r"^(=+)$", txt, re.M):
    print(f"  分隔线: len={len(m.group(1))}")
    break

blocks = re.split(r"={20,}\n", txt)
print("  blocks:", len(blocks))
for i, b in enumerate(blocks):
    head = b.strip().split("\n")[0] if b.strip() else "(空)"
    print(f"   [{i}] head={head[:60]!r}")
PY

echo
echo "########## 2) 用 repr 看真实分隔线是否带空格/退格 ##########"
/opt/conda/bin/python - <<'PY'
import glob, os
L = "/root/rivermind-data/logs"
fn = sorted(glob.glob(f"{L}/eval_hard_N0_*.log"), key=os.path.getmtime)[-1]
raw = open(fn, "rb").read()
i = raw.find("困难子集 · 全集".encode("utf-8"))
print("  byte offset:", i)
print("  该处前 120 字节 repr:", repr(raw[max(0, i - 120):i + 40]))
PY

echo
echo "########## 3) 新脚本 parse() 直接跑，打印每一步 ##########"
VARA=N0 /opt/conda/bin/python - <<'PY'
import re, os, glob
L = "/root/rivermind-data/logs"
A = os.environ["VARA"]

def parse(fn):
    if not fn or not os.path.exists(fn):
        print("   parse: fn 无效", fn)
        return {}
    txt = open(fn, encoding="utf-8", errors="ignore").read().replace("\r", "\n")
    blocks = re.split(r"={20,}\n", txt)
    print("   parse: blocks =", len(blocks))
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
                pass
            continue
        print(f"   进入 scope={cur} 的 block, head={head[:40]!r}")
        for line in b.split("\n"):
            line = line.strip()
            for br in ("rgb", "ir", "fuse", "fuse_ir"):
                if line.startswith(br + " ") or re.match(rf"^{br}\s+\d", line):
                    p = line.split()
                    if len(p) >= 5 and p[0] == br:
                        out.setdefault(cur, {})[br] = {"map": float(p[1])}
                        print(f"    抓到 {cur}/{br} -> {p[1]}")
                    else:
                        print(f"    [跳过] line={line[:50]!r} len(p)={len(p)} p0={p[0] if p else None}")
    return out

fs = sorted(glob.glob(f"{L}/eval_hard_{A}_*.log"), key=os.path.getmtime)
print("   newest:", fs[-1] if fs else None)
r = parse(fs[-1] if fs else None)
print("   parse 结果:", r)
PY

echo "DIAG2_DONE"
