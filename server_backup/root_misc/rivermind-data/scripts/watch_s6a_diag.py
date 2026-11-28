# -*- coding: utf-8 -*-
"""S6a 训练完成后自动跑融合归因探针（drop_rgb_term + ir_only），产出判据①结果。

背景：S6a 的成败判据不是训练 mAP，而是训练后对 best.pt 做「去掉融合颈 RGB 加性项」
的因果探针——若 fuse 下降 < 0.15 才算真正治本（S5 为 −0.56，S4 为 −0.47）。

本看守：
  1. 轮询 v2_S6a_s0/results.csv，等到出现第 100 行（训练结束）且训练进程消失；
  2. 自动运行 diag_fusion_attribution.py --mask-mode drop_rgb_term --also-ir-only；
  3. 解析 JSON，打印/落盘关键判据（fuse 基准→掩码、下降幅度、是否 <0.15），
     并与 S4(−0.4710) / S5(−0.5594) 并列对照。
  4. 落标记 .s6a_diag.done，退出。

安全：只在训练确认结束后才跑（避免与训练争 GPU）；若训练中途消失但无 100 行，
则告警退出，不误跑探针。
"""
import csv, json, os, subprocess, time
from datetime import datetime

ROOT = "/root/rivermind-data"
PROJ = f"{ROOT}/MutilModel_3485988898"
CSV = f"{PROJ}/ResTest/v2_S6a_s0/results.csv"
WEIGHTS = f"{PROJ}/ResTest/v2_S6a_s0/weights/best.pt"
DATA = f"{ROOT}/uav_data_v2/data.yaml"
SC = f"{ROOT}/scripts/diag_fusion_attribution.py"
PY = "/opt/conda/bin/python3"
OUT = f"{ROOT}/logs/v2_S6a_ep_watch.log"          # 与 ep 看守共用同一日志
JSON_OUT = f"{ROOT}/logs/diag_v2_S6a_s0.json"
LOG = f"{ROOT}/logs/diag_v2_S6a_s0.log"
DONE = f"{ROOT}/logs/.s6a_diag.done"
INTERVAL = 300
REF_DELTA = {"S4": -0.4710, "S5": -0.5594}          # 已知 reliable 臂的 drop_rgb_term 变化


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def last_epoch():
    try:
        with open(CSV, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("epoch")]
        return max(int(float(r["epoch"])) for r in rows) if rows else None
    except (FileNotFoundError, OSError, ValueError):
        return None


def alive():
    return subprocess.run(["pgrep", "-f", "name v2_S6a_s0"], capture_output=True).returncode == 0


def run_probe():
    log("开始运行 drop_rgb_term 探针 ...")
    cmd = [PY, "-u", SC, "--weights", WEIGHTS, "--data", DATA,
           "--imgsz", "640", "--batch", "32", "--workers", "4", "--device", "0",
           "--mask-mode", "drop_rgb_term", "--also-ir-only", "--out", JSON_OUT]
    with open(LOG, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    log(f"探针结束 rc={rc}，log={LOG}")
    return rc


def report():
    try:
        with open(JSON_OUT, encoding="utf-8") as f:
            j = json.load(f)
    except (FileNotFoundError, OSError, json.JSONDecodeError) as e:
        log(f"探针 JSON 读取失败：{e}"); return
    base = j.get("map50_95_overall_base", {})
    mask = j.get("map50_95_overall_masked", {})
    b, m = base.get("fuse"), mask.get("fuse")
    d = j.get("delta_fuse_overall")
    log("")
    log("=" * 74)
    log("S6a 判据① 结果（drop_rgb_term）")
    log("=" * 74)
    log(f"  fuse 基准 = {b}   掩码后 = {m}   变化 = {d}")
    for k, v in REF_DELTA.items():
        log(f"  对照 {k}: 变化 = {v}")
    if d is None:
        log("  判读：数据不足")
    elif d > -0.15:
        log("  判读：✔ fuse 下降 < 0.15 —— 门控有效，伪融合显著缓解（改动 A 成功）")
    elif d > -0.35:
        log("  判读：△ fuse 下降在 [0.15, 0.35) —— 部分缓解，门控未完全治本，可考虑加 L_gate/换 base")
    else:
        log(f"  判读：✘ fuse 下降 {d:.4f} 仍很大 —— 门控未打破依赖（接近 S4/S5），需调结构")
    # 顺带看 IR 分支存活（fuse_ir 不应塌）
    fi = mask.get("fuse_ir")
    log(f"  参考：掩码后 fuse_ir = {fi}（应保持不塌，说明 IR 通路存活）")
    log("")


def main():
    log("post-train 探针看守启动：等 S6a 训练结束（第100轮）后自动跑 drop_rgb_term")
    dead = 0
    while True:
        if os.path.exists(DONE):
            log("已存在 .s6a_diag.done，看守退出"); return
        le = last_epoch()
        a = alive()
        if (le is not None and le >= 100 and not a):
            log(f"检测到训练结束（last_epoch={le}，进程已退出），准备跑探针")
            if run_probe() == 0:
                report(); open(DONE, "w").close()
            else:
                log("探针非零退出，未落 done 标记，将在下一轮重试")
            if os.path.exists(DONE):
                log("看守退出"); return
        elif not a:
            dead += 1
            log(f"警告：S6a 进程不存在但未达 100 轮（last_epoch={le}），{dead}/6")
            if dead >= 6:
                log("训练疑似异常终止，看守退出（不跑探针，请人工确认）"); return
        else:
            dead = 0
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
