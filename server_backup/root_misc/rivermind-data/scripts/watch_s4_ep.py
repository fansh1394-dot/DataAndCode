# -*- coding: utf-8 -*-
"""S4 里程碑看守：到 ep10 / ep30 自动出一份 both 帧体检。

为什么挂在服务器端而不是在会话里轮询：
  S4 跑满 100 轮要十几小时，会话不保证一直在；用 setsid 脱离终端常驻最稳。
  每 INTERVAL 秒读一次 results.csv，命中里程碑就写一份报告到 OUT，并落标记防重复。

体检口径（回答「p=0.5 逐样本屏蔽有没有伤到 both 帧」）：
  - both 子集：fuse / rgb / ir 的 mAP50-95
      · rgb 是**对照组**：屏蔽只作用在融合分支，rgb 头的通路不该受影响
      · fuse 是**观察组**：若明显低于 A4/N0 同 epoch，说明 p=0.5 太狠
  - only_rgb / only_ir：融合在单模态可见帧上的行为
  - 总体 fuse 与 gain_over_rgb
  - 训练损失 train/cls_loss_fuse 与 train/cls_loss_rgb（对照 A4 同 epoch）
      · 预期：fuse 损失升高（屏蔽确实咬住）、rgb 损失不变（未误伤）
        —— 这是「屏蔽生效」的直接证据，比 mAP 更早可见
"""
import csv
import os
import subprocess
import time
from datetime import datetime

ROOT = "/root/rivermind-data"
BASE = f"{ROOT}/MutilModel_3485988898/ResTest"
OUT = f"{ROOT}/logs/v2_S4_ep_watch.log"
CSV_S4 = f"{BASE}/v2_S4_s0/results.csv"
CSV_REF = {"A4": f"{BASE}/v2_A4_s0/results.csv", "N0": f"{BASE}/v2_N0_s0/results.csv"}
MILESTONES = (10, 30)
INTERVAL = 600          # 10 分钟轮询一次
DEAD_LIMIT = 3          # 连续 N 次读不到"训练在跑"且里程碑未齐 -> 退出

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
    """取指定 epoch 的行；没有就取 <= epoch 的最后一个（val 可能跳轮）。"""
    hit = [r for r in rows if r.get("epoch") and int(float(r["epoch"])) == epoch]
    if hit:
        return hit[0]
    prev = [r for r in rows if r.get("epoch") and int(float(r["epoch"])) <= epoch]
    return prev[-1] if prev else None


def f(row, key):
    if not row:
        return None
    v = row.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt(v, nd=4):
    return "  --  " if v is None else f"{v:.{nd}f}"


def block(title, items):
    """items: [(label, s4, refs{name:val})]"""
    log(f"  {title}")
    for label, s4, refs in items:
        s = "  ".join(f"{n}={fmt(v)}" for n, v in refs.items())
        d = ""
        a4 = refs.get("A4")
        if s4 is not None and a4 is not None:
            d = f"   Δ(S4-A4)={s4 - a4:+.4f}"
        log(f"    {label:<22} S4={fmt(s4)}   {s}{d}")


def report(epoch):
    s4 = read_rows(CSV_S4)
    r4 = row_at(s4, epoch)
    refs = {n: row_at(read_rows(p), epoch) for n, p in CSV_REF.items()}
    if r4 is None:
        log(f"里程碑 ep{epoch}: 找不到 S4 的 ep{epoch} 行，跳过")
        return

    log("")
    log("=" * 74)
    log(f"S4 里程碑体检  ep{epoch}   （对照取同 epoch 的 A4 / N0）")
    log("=" * 74)

    both = []
    for b in ("fuse", "rgb", "ir", "fuse_ir"):
        both.append((f"both/{b}",
                     f(r4, SUB.format(b=b, s="both")),
                     {n: f(r, SUB.format(b=b, s="both")) for n, r in refs.items()}))
    block("① both 帧（双模态都可见）——rgb 为对照组，fuse 为观察组", both)

    orb = []
    for b in ("fuse", "rgb"):
        orb.append((f"only_rgb/{b}",
                    f(r4, SUB.format(b=b, s="only_rgb")),
                    {n: f(r, SUB.format(b=b, s="only_rgb")) for n, r in refs.items()}))
    for b in ("ir", "fuse_ir"):
        orb.append((f"only_ir/{b}",
                    f(r4, SUB.format(b=b, s="only_ir")),
                    {n: f(r, SUB.format(b=b, s="only_ir")) for n, r in refs.items()}))
    block("② 单模态可见帧", orb)

    ov = [(f"overall/{b}", f(r4, OV.format(b=b)),
           {n: f(r, OV.format(b=b)) for n, r in refs.items()})
          for b in ("fuse", "rgb", "ir")]
    ov.append(("gain_over_rgb", f(r4, "metrics/fusion_gain_over_rgb"),
               {n: f(r, "metrics/fusion_gain_over_rgb") for n, r in refs.items()}))
    block("③ 总体", ov)

    ls = [("train/cls_loss_fuse", f(r4, "train/cls_loss_fuse"),
           {n: f(r, "train/cls_loss_fuse") for n, r in refs.items()}),
          ("train/cls_loss_rgb", f(r4, "train/cls_loss_rgb"),
           {n: f(r, "train/cls_loss_rgb") for n, r in refs.items()})]
    block("④ 训练损失（预期：fuse 升、rgb 不变 → 屏蔽咬住了）", ls)

    # 判读
    cf, cr = f(r4, "train/cls_loss_fuse"), f(r4, "train/cls_loss_rgb")
    af, ar = f(refs.get("A4"), "train/cls_loss_fuse"), f(refs.get("A4"), "train/cls_loss_rgb")
    sb, ab = f(r4, SUB.format(b="fuse", s="both")), f(refs.get("A4"), SUB.format(b="fuse", s="both"))
    verdict = []
    if cf is not None and af is not None:
        verdict.append("fuse 损失已升高 → 屏蔽生效" if cf > af * 1.02
                       else "fuse 损失未见升高 → 屏蔽可能没咬住，需排查")
    if cr is not None and ar is not None:
        verdict.append("rgb 损失未受影响（预期）" if abs(cr - ar) <= max(0.02 * ar, 0.05)
                       else "rgb 损失异常变化 → 屏蔽可能漏到了 rgb 通路")
    if sb is not None and ab is not None:
        d = sb - ab
        verdict.append(f"both/fuse 相对 A4 同 epoch {'更好' if d > 0 else '更差'} {abs(d):.4f}"
                       + ("（未伤到 both 帧）" if d > -0.005 else "（p=0.5 可能过狠，考虑回退 p=0.3）"))
    log("  判读：" + "；".join(verdict) if verdict else "  判读：数据不足")
    log("")


def training_alive():
    r = subprocess.run(["pgrep", "-f", "name v2_S4_s0"], capture_output=True, text=True)
    return r.returncode == 0


def main():
    log(f"看守启动 MILESTONES={MILESTONES} INTERVAL={INTERVAL}s CSV={CSV_S4}")
    done = set()
    dead_streak = 0
    while True:
        rows = read_rows(CSV_S4)
        last = None
        if rows:
            ep = [int(float(r["epoch"])) for r in rows if r.get("epoch")]
            last = max(ep) if ep else None
        for m in MILESTONES:
            marker = f"{ROOT}/logs/.s4_watch_ep{m}.done"
            if m in done or os.path.exists(marker):
                done.add(m)
                continue
            if last is not None and last >= m:
                report(m)
                open(marker, "w").close()
                done.add(m)
        if len(done) == len(MILESTONES):
            log("两个里程碑均已出报告，看守退出")
            return
        if training_alive():
            dead_streak = 0
        else:
            dead_streak += 1
            log(f"警告：未发现 S4 训练进程（连续 {dead_streak}/{DEAD_LIMIT}）；"
                f"当前 last_epoch={last}，未完成的里程碑={[m for m in MILESTONES if m not in done]}")
            if dead_streak >= DEAD_LIMIT:
                log("S4 进程已消失且里程碑未齐，看守退出（请人工确认 S4 是否异常中断）")
                return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()