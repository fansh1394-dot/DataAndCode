# -*- coding: utf-8 -*-
"""S7 里程碑看守：ep10 / ep30 出 both 帧体检（对照 S6a / S5 / N0）。

S7 = 门控融合 + 逐样本 drop-RGB(p=0.2) + fuse←ir 蒸馏(1.0)。
过程观察重点：cls_loss_fuse 应显著高于 S6a（因 drop-RGB + 蒸馏在逼融合头学 IR），
但 both/fuse 不应被压死（避免重演 S5 的 -0.56）。
**最终判据仍是训练后 drop_rgb_term 探针（fuse 下降 <0.15）**，非训练曲线。
"""
import csv, os, subprocess, time
from datetime import datetime

ROOT = "/root/rivermind-data"
BASE = f"{ROOT}/MutilModel_3485988898/ResTest"
OUT = f"{ROOT}/logs/v2_S7_ep_watch.log"
CSV_S7 = f"{BASE}/v2_S7_s0/results.csv"
CSV_REF = {"S6a": f"{BASE}/v2_S6a_s0/results.csv", "S5": f"{BASE}/v2_S5_s0/results.csv",
           "N0": f"{BASE}/v2_N0_s0/results.csv"}
MILESTONES = (10, 30)
INTERVAL = 600
DEAD_LIMIT = 3
OV = "metrics/{b}/metrics/mAP50-95(B)"
SUB = "metrics/subset/{b}/{s}/metrics/mAP50-95(B)"


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_rows(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (FileNotFoundError, OSError):
        return []


def row_at(rows, ep):
    hit = [r for r in rows if r.get("epoch") and int(float(r["epoch"])) == ep]
    if hit:
        return hit[0]
    prev = [r for r in rows if r.get("epoch") and int(float(r["epoch"])) <= ep]
    return prev[-1] if prev else None


def f(row, key):
    if not row:
        return None
    try:
        return float(row.get(key))
    except (TypeError, ValueError):
        return None


def fmt(v):
    return "  --  " if v is None else f"{v:.4f}"


def block(title, items):
    log(f"  {title}")
    for label, sv, refs in items:
        s = "  ".join(f"{n}={fmt(v)}" for n, v in refs.items())
        log(f"    {label:<20} S7={fmt(sv)}   {s}")


def report(ep):
    r7 = row_at(read_rows(CSV_S7), ep)
    refs = {n: row_at(read_rows(p), ep) for n, p in CSV_REF.items()}
    if r7 is None:
        log(f"里程碑 ep{ep}: 找不到 S7 行，跳过"); return
    log(""); log("=" * 74)
    log(f"S7 里程碑体检  ep{ep}   （对照 S6a / S5 / N0 同 epoch）")
    log("=" * 74)
    block("① both 帧", [(f"both/{b}", f(r7, SUB.format(b=b, s="both")),
                        {n: f(r, SUB.format(b=b, s="both")) for n, r in refs.items()})
                       for b in ("fuse", "rgb", "ir")])
    block("② 增益与损失", [
        ("gain_over_rgb", f(r7, "metrics/fusion_gain_over_rgb"),
         {n: f(r, "metrics/fusion_gain_over_rgb") for n, r in refs.items()}),
        ("cls_loss_fuse", f(r7, "train/cls_loss_fuse"),
         {n: f(r, "train/cls_loss_fuse") for n, r in refs.items()}),
        ("cls_loss_rgb", f(r7, "train/cls_loss_rgb"),
         {n: f(r, "train/cls_loss_rgb") for n, r in refs.items()})])
    sb = f(r7, SUB.format(b="fuse", s="both")); s6b = f(refs.get("S6a"), SUB.format(b="fuse", s="both"))
    cf = f(r7, "train/cls_loss_fuse"); c6 = f(refs.get("S6a"), "train/cls_loss_fuse")
    v = []
    if cf is not None and c6 is not None:
        v.append(f"cls_loss_fuse 相对 S6a {'更高（蒸馏/屏蔽在逼融合学 IR，预期）' if cf > c6 else '更低（异常）'}")
    if sb is not None and s6b is not None:
        v.append(f"both/fuse 相对 S6a {'领先' if sb >= s6b else '落后'} {abs(sb - s6b):.4f}")
    v.append("最终判据：训练后 drop_rgb_term 探针 fuse 下降 <0.15")
    log("  判读：" + "；".join(v)); log("")


def alive():
    return subprocess.run(["pgrep", "-f", "name v2_S7_s0"], capture_output=True).returncode == 0


def main():
    log(f"S7 看守启动 MILESTONES={MILESTONES} CSV={CSV_S7}")
    done, dead = set(), 0
    while True:
        rows = read_rows(CSV_S7)
        last = None
        if rows:
            ep = [int(float(r["epoch"])) for r in rows if r.get("epoch")]
            last = max(ep) if ep else None
        for m in MILESTONES:
            mk = f"{ROOT}/logs/.s7_watch_ep{m}.done"
            if m in done or os.path.exists(mk):
                done.add(m); continue
            if last is not None and last >= m:
                report(m); open(mk, "w").close(); done.add(m)
        if len(done) == len(MILESTONES):
            log("两个里程碑均已出报告，看守退出"); return
        if alive():
            dead = 0
        else:
            dead += 1
            log(f"警告：未发现 S7 训练进程（{dead}/{DEAD_LIMIT}），last_epoch={last}")
            if dead >= DEAD_LIMIT:
                log("S7 进程消失且里程碑未齐，看守退出"); return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
