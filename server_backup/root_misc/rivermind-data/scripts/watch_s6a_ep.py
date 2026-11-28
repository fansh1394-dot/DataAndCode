# -*- coding: utf-8 -*-
"""S6a 里程碑看守：ep10 / ep30 自动出 both 帧体检（对照 S5/A4/N0）。

S6a = 改动 A（GatedReliabilityFusion, base=rgb, gate=channel，无 RGB 屏蔽）。
本看守额外关注：both/fuse 是否 ≥ S5、gain_over_rgb 是否转正——
但**最终判据仍是训练后的 drop_rgb_term 探针**（fuse 下降 < 0.15），非训练曲线。
"""
import csv, os, subprocess, time
from datetime import datetime

ROOT = "/root/rivermind-data"
BASE = f"{ROOT}/MutilModel_3485988898/ResTest"
OUT = f"{ROOT}/logs/v2_S6a_ep_watch.log"
CSV_S6 = f"{BASE}/v2_S6a_s0/results.csv"
CSV_REF = {
    "S5": f"{BASE}/v2_S5_s0/results.csv",
    "A4": f"{BASE}/v2_A4_s0/results.csv",
    "N0": f"{BASE}/v2_N0_s0/results.csv",
}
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


def read_rows(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (FileNotFoundError, OSError):
        return []


def row_at(rows, epoch):
    hit = [r for r in rows if r.get("epoch") and int(float(r["epoch"])) == epoch]
    if hit:
        return hit[0]
    prev = [r for r in rows if r.get("epoch") and int(float(r["epoch"])) <= epoch]
    return prev[-1] if prev else None


def f(row, key):
    if not row:
        return None
    try:
        return float(row.get(key))
    except (TypeError, ValueError):
        return None


def fmt(v, nd=4):
    return "  --  " if v is None else f"{v:.{nd}f}"


def block(title, items):
    log(f"  {title}")
    for label, s6, refs in items:
        s = "  ".join(f"{n}={fmt(v)}" for n, v in refs.items())
        log(f"    {label:<22} S6a={fmt(s6)}   {s}")


def report(epoch):
    r6 = row_at(read_rows(CSV_S6), epoch)
    refs = {n: row_at(read_rows(p), epoch) for n, p in CSV_REF.items()}
    if r6 is None:
        log(f"里程碑 ep{epoch}: 找不到 S6a 的 ep{epoch} 行，跳过")
        return
    log("")
    log("=" * 74)
    log(f"S6a 里程碑体检  ep{epoch}   （对照取同 epoch 的 S5 / A4 / N0）")
    log("=" * 74)
    block("① both 帧（双模态都可见）", [
        (f"both/{b}", f(r6, SUB.format(b=b, s="both")),
         {n: f(r, SUB.format(b=b, s="both")) for n, r in refs.items()})
        for b in ("fuse", "rgb", "ir", "fuse_ir")])
    block("② 单模态可见帧", [
        ("only_rgb/fuse", f(r6, SUB.format(b="fuse", s="only_rgb")),
         {n: f(r, SUB.format(b="fuse", s="only_rgb")) for n, r in refs.items()}),
        ("only_ir/ir", f(r6, SUB.format(b="ir", s="only_ir")),
         {n: f(r, SUB.format(b="ir", s="only_ir")) for n, r in refs.items()})])
    block("③ 总体 + 增益", [
        ("overall/fuse", f(r6, OV.format(b="fuse")),
         {n: f(r, OV.format(b="fuse")) for n, r in refs.items()}),
        ("gain_over_rgb", f(r6, "metrics/fusion_gain_over_rgb"),
         {n: f(r, "metrics/fusion_gain_over_rgb") for n, r in refs.items()})])
    block("④ 训练损失", [
        ("cls_loss_fuse", f(r6, "train/cls_loss_fuse"),
         {n: f(r, "train/cls_loss_fuse") for n, r in refs.items()}),
        ("cls_loss_rgb", f(r6, "train/cls_loss_rgb"),
         {n: f(r, "train/cls_loss_rgb") for n, r in refs.items()})])
    sb = f(r6, SUB.format(b="fuse", s="both"))
    s5b = f(refs.get("S5"), SUB.format(b="fuse", s="both"))
    n0b = f(refs.get("N0"), SUB.format(b="fuse", s="both"))
    gr = f(r6, "metrics/fusion_gain_over_rgb")
    v = []
    if sb is not None and s5b is not None:
        v.append(f"both/fuse 相对 S5 {'领先' if sb >= s5b else '落后'} {abs(sb - s5b):.4f}")
    if gr is not None:
        v.append(f"gain_over_rgb={gr:+.4f}" + ("（已转正）" if gr > 0.003 else "（仍偏弱）"))
    v.append("注意：曲线仅供过程观察，最终判据是训练后 drop_rgb_term 探针（fuse 下降<0.15）")
    log("  判读：" + "；".join(v))
    log("")


def alive():
    return subprocess.run(["pgrep", "-f", "name v2_S6a_s0"], capture_output=True).returncode == 0


def main():
    log(f"看守启动 MILESTONES={MILESTONES} CSV={CSV_S6}")
    done, dead = set(), 0
    while True:
        rows = read_rows(CSV_S6)
        last = None
        if rows:
            ep = [int(float(r["epoch"])) for r in rows if r.get("epoch")]
            last = max(ep) if ep else None
        for m in MILESTONES:
            marker = f"{ROOT}/logs/.s6a_watch_ep{m}.done"
            if m in done or os.path.exists(marker):
                done.add(m); continue
            if last is not None and last >= m:
                report(m); open(marker, "w").close(); done.add(m)
        if len(done) == len(MILESTONES):
            log("两个里程碑均已出报告，看守退出"); return
        if alive():
            dead = 0
        else:
            dead += 1
            log(f"警告：未发现 S6a 训练进程（{dead}/{DEAD_LIMIT}），last_epoch={last}")
            if dead >= DEAD_LIMIT:
                log("S6a 进程消失且里程碑未齐，看守退出"); return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
