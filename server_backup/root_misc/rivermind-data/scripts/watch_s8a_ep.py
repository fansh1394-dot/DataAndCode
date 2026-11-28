# -*- coding: utf-8 -*-
"""S8a 里程碑看守：ep10 / ep30 出体检，并在 ep30 做止损判定。

S8a = 门控融合 + 逐样本 drop-RGB(p=0.2) + 加强 fuse 头权重(2.0)，无蒸馏（B4-a）。
判定项：
  - 过程：cls_loss_fuse 应高于 S6a（drop-RGB+高权重在逼融合学 IR），both/fuse 不应被压死；
  - 止损：ep30 时 both/fuse 落后 S6a 超 0.015 且 gain_over_rgb 仍为负 -> 建议停止。
最终判据仍是训练后 drop_rgb_term 探针。
"""
import csv, os, subprocess, time
from datetime import datetime

ROOT = "/root/rivermind-data"
BASE = f"{ROOT}/MutilModel_3485988898/ResTest"
OUT = f"{ROOT}/logs/v2_S8a_ep_watch.log"
CSV = f"{BASE}/v2_S8a_s0/results.csv"
REF = {"S6a": f"{BASE}/v2_S6a_s0/results.csv", "S5": f"{BASE}/v2_S5_s0/results.csv",
       "S7": f"{BASE}/v2_S7_s0/results.csv", "N0": f"{BASE}/v2_N0_s0/results.csv"}
MILESTONES = (10, 30)
INTERVAL = 600
DEAD_LIMIT = 3
SUB = "metrics/subset/{b}/{s}/metrics/mAP50-95(B)"


def log(m):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {m}"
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


def f(row, k):
    if not row:
        return None
    try:
        return float(row.get(k))
    except (TypeError, ValueError):
        return None


def fmt(v):
    return "  --  " if v is None else f"{v:.4f}"


def report(ep):
    r = row_at(read_rows(CSV), ep)
    refs = {n: row_at(read_rows(p), ep) for n, p in REF.items()}
    if r is None:
        log(f"里程碑 ep{ep}: 找不到 S8a 行，跳过"); return
    log(""); log("=" * 74)
    log(f"S8a 里程碑体检  ep{ep}   （对照 S6a / S5 / S7 / N0 同 epoch）")
    log("=" * 74)
    for label, key in [("both/fuse", SUB.format(b="fuse", s="both")),
                       ("both/rgb", SUB.format(b="rgb", s="both")),
                       ("gain_over_rgb", "metrics/fusion_gain_over_rgb"),
                       ("cls_loss_fuse", "train/cls_loss_fuse"),
                       ("cls_loss_rgb", "train/cls_loss_rgb")]:
        line = f"    {label:<16} S8a={fmt(f(r,key))}   " + \
               "  ".join(f"{n}={fmt(f(rr,key))}" for n, rr in refs.items())
        log(line)
    # 止损判定
    sb = f(r, SUB.format(b="fuse", s="both"))
    s6 = f(refs.get("S6a"), SUB.format(b="fuse", s="both"))
    gr = f(r, "metrics/fusion_gain_over_rgb")
    v = []
    if sb is not None and s6 is not None:
        v.append(f"both/fuse 相对 S6a {'领先' if sb >= s6 else '落后'} {abs(sb-s6):.4f}")
        if ep >= 30 and (sb - s6) < -0.015:
            v.append("⚠️ 触发止损线（落后 S6a 超 0.015）")
    if gr is not None:
        v.append(f"gain_over_rgb={gr:+.4f}" + ("（已转正）" if gr > 0 else "（仍为负）"))
        if ep >= 30 and gr < 0 and sb is not None and s6 is not None and (sb - s6) < -0.015:
            v.append("综合：建议停止 S8a（两项止损均触发）")
    log("  判读：" + "；".join(v)); log("")


def alive():
    return subprocess.run(["pgrep", "-f", "name v2_S8a_s0"], capture_output=True).returncode == 0


def main():
    log(f"S8a 看守启动 MILESTONES={MILESTONES} CSV={CSV}")
    done, dead = set(), 0
    while True:
        rows = read_rows(CSV)
        last = None
        if rows:
            eps = [int(float(r["epoch"])) for r in rows if r.get("epoch")]
            last = max(eps) if eps else None
        for m in MILESTONES:
            mk = f"{ROOT}/logs/.s8a_watch_ep{m}.done"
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
            log(f"警告：未发现 S8a 训练进程（{dead}/{DEAD_LIMIT}），last_epoch={last}")
            if dead >= DEAD_LIMIT:
                log("S8a 进程消失且里程碑未齐，看守退出"); return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
