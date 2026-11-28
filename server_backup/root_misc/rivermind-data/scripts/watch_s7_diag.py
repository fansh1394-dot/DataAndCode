# -*- coding: utf-8 -*-
"""S7 训练后自动跑 drop_rgb_term 探针（B3 成败判据①）。
训练结束（第100轮且进程退出）后自动执行 diag_fusion_attribution.py --also-ir-only --also-scaled。
"""
import csv, json, os, subprocess, time
from datetime import datetime

ROOT = "/root/rivermind-data"
PROJ = f"{ROOT}/MutilModel_3485988898"
CSV = f"{PROJ}/ResTest/v2_S7_s0/results.csv"
WEIGHTS = f"{PROJ}/ResTest/v2_S7_s0/weights/best.pt"
DATA = f"{ROOT}/uav_data_v2/data.yaml"
SC = f"{ROOT}/scripts/diag_fusion_attribution.py"
PY = "/opt/conda/bin/python3"
OUT = f"{ROOT}/logs/v2_S7_ep_watch.log"
JSON_OUT = f"{ROOT}/logs/diag_v2_S7_s0.json"
LOG = f"{ROOT}/logs/diag_v2_S7_s0.log"
DONE = f"{ROOT}/logs/.s7_diag.done"
INTERVAL = 300
REF = {"S6a": -0.7123, "S5": -0.5594, "S4": -0.4710}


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
    return subprocess.run(["pgrep", "-f", "name v2_S7_s0"], capture_output=True).returncode == 0


def run_probe():
    log("开始运行 drop_rgb_term 探针 ...")
    cmd = [PY, "-u", SC, "--weights", WEIGHTS, "--data", DATA,
           "--imgsz", "640", "--batch", "32", "--workers", "4", "--device", "0",
           "--mask-mode", "drop_rgb_term", "--also-ir-only", "--also-scaled",
           "--out", JSON_OUT]
    with open(LOG, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    log(f"探针结束 rc={rc}")
    return rc


def report():
    try:
        with open(JSON_OUT, encoding="utf-8") as f:
            j = json.load(f)
    except (FileNotFoundError, OSError, json.JSONDecodeError) as e:
        log(f"探针 JSON 读取失败：{e}"); return
    b = j.get("map50_95_overall_base", {}).get("fuse")
    m = j.get("map50_95_overall_masked", {}).get("fuse")
    d = j.get("delta_fuse_overall")
    log(""); log("=" * 74); log("S7 判据① 结果（drop_rgb_term）"); log("=" * 74)
    log(f"  fuse 基准={b}  掩码后={m}  变化={d}")
    for k, v in REF.items():
        log(f"  对照 {k}: {v}")
    if d is None:
        log("  判读：数据不足")
    elif d > -0.15:
        log("  判读：✔ B3 成功 —— fuse 下降 <0.15，融合头已能独立使用 IR（伪融合根治）")
    elif d > -0.35:
        log("  判读：△ B3 部分有效 —— 相对 S6a(-0.71)/S5(-0.56) 大幅改善但未达标，需调力度/机制")
    else:
        log(f"  判读：✘ B3 未奏效 —— 下降 {d:.4f} 仍接近 S5/S6a，监督未能逼融合用 IR")
    log("")


def main():
    log("post-train 探针看守启动：等 S7 训练结束（第100轮）后自动跑 drop_rgb_term")
    dead = 0
    while True:
        if os.path.exists(DONE):
            log("已存在 .s7_diag.done，退出"); return
        le = last_epoch(); a = alive()
        if (le is not None and le >= 100 and not a):
            log(f"训练结束（last_epoch={le}），跑探针")
            if run_probe() == 0:
                report(); open(DONE, "w").close()
            if os.path.exists(DONE):
                log("看守退出"); return
        elif not a:
            dead += 1
            log(f"警告：S7 进程不存在但未达 100 轮（last_epoch={le}），{dead}/6")
            if dead >= 6:
                log("训练疑似异常终止，看守退出"); return
        else:
            dead = 0
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
