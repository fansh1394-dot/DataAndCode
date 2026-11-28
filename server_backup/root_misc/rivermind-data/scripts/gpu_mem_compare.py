#!/usr/bin/env python3
"""从训练日志的 Epoch 表格里提取每轮 GPU_mem（第2列），对比 S9_fix 与历史实验。"""
import re
from pathlib import Path

LOGS = {
    "v2_S9_fix_s0": "/root/rivermind-data/logs/v2_S9_fix_s0_run.log",
    "v2_S6a_s0":    "/root/rivermind-data/logs/v2_S6a_run.log",
    "v2_S8a_s0":    "/root/rivermind-data/logs/v2_S8a_run.log",
    "v2_N0_s0":     "/root/rivermind-data/logs/v2_N0_run.log",
}

# 训练进度行的样子（\r 分隔后）：
# "   1/100   0.605G  1.234 ..."  或 "  1/100   16.8G ..."
pat = re.compile(r"^\s*(\d+)/(\d+)\s+([\d.]+)([GM])")

for name, p in LOGS.items():
    f = Path(p)
    if not f.exists():
        print(f"{name:<16} 日志不存在 ({p})")
        continue
    txt = f.read_text(errors="ignore").replace("\r", "\n")
    # 取每个 epoch 的第一条进度行
    seen = {}
    for line in txt.splitlines():
        m = pat.match(line)
        if not m:
            continue
        ep = int(m.group(1))
        val = float(m.group(3))
        unit = m.group(4)
        gib = val if unit == "G" else val / 1024.0
        if ep not in seen:
            seen[ep] = gib
    if not seen:
        print(f"{name:<16} 未解析到 GPU_mem 行")
        continue
    eps = sorted(seen)
    sample = [f"ep{e}={seen[e]:.2f}G" for e in eps[:6]]
    print(f"{name:<16} 共 {len(seen)} 轮 | " + "  ".join(sample))
