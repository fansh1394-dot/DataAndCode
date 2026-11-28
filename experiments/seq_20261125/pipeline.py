"""按冻结协议串行训练、诊断、条件确认；记录退出码，支持人工重启后的续训。"""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJ = Path(os.environ["MM_PROJ"])
sys.path.insert(0, str(PROJ))
PY = sys.executable
DATA = Path("/root/rivermind-fs/mendeley_seq_v1/data.yaml")
CFG = "ultralytics/cfg/models/mm/detect/yolo26/base/yolo26n-mm-dual-fusion-concat.yaml"


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def log(text):
    print(time.strftime("[%Y-%m-%d %H:%M:%S UTC] ", time.gmtime()) + text, flush=True)


def wait_for_gpu(tag, argv):
    """实例重启后GPU可能已被其他任务占用；等待空闲，不修改实验批量。"""
    gpu_entries = {"launch_train.py", "evaluate.py", "diagnose.py"}
    if not any(Path(arg).name in gpu_entries for arg in argv):
        return
    stable = 0
    last_report = 0.0
    while stable < 3:
        try:
            probe = subprocess.run(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15, check=True,
            )
            free, utilization = [int(v.strip()) for v in probe.stdout.strip().splitlines()[0].split(",")]
            ready = free >= 21000 and utilization <= 5
        except (subprocess.SubprocessError, ValueError, IndexError):
            free, utilization, ready = None, None, False
        stable = stable + 1 if ready else 0
        status = {"stage": tag, "state": "waiting_gpu", "pid": os.getpid(), "command": argv,
                  "gpu_free_mib": free, "gpu_utilization_pct": utilization, "required_free_mib": 21000,
                  "required_max_utilization_pct": 5, "stable_checks": stable, "required_checks": 3,
                  "checked_utc": time.strftime("%FT%TZ", time.gmtime())}
        write(ROOT / "status" / "current.json", status)
        if time.monotonic() - last_report >= 60 or stable == 3:
            log(f"WAIT_GPU {tag} free_mib={free} utilization={utilization} stable={stable}/3")
            last_report = time.monotonic()
        if stable < 3:
            time.sleep(15)


def command(tag, argv, extra_env=None):
    done = ROOT / "status" / (tag + ".json")
    if done.exists() and json.loads(done.read_text())["returncode"] == 0:
        log("SKIP_COMPLETED " + tag)
        return
    wait_for_gpu(tag, argv)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    log("START " + tag)
    write(ROOT / "status" / "current.json", {"stage": tag, "state": "running", "command": argv, "start_utc": time.strftime("%FT%TZ", time.gmtime())})
    with (ROOT / "logs" / (tag + ".log")).open("a", buffering=1) as f:
        f.write("\nCOMMAND " + json.dumps(argv) + "\n")
        p = subprocess.Popen(argv, cwd=PROJ, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        write(ROOT / "status" / "current.json", {"stage": tag, "state": "running", "pid": p.pid, "command": argv})
        rc = p.wait()
    write(done, {"stage": tag, "returncode": rc, "command": argv, "end_utc": time.strftime("%FT%TZ", time.gmtime())})
    log(f"END {tag} rc={rc}")
    if rc:
        raise RuntimeError(f"{tag} failed with {rc}; see {ROOT / 'logs' / (tag + '.log')}")


def train(name, seed=0, method="baseline", async_mild=False):
    if (ROOT / "status" / (name + ".json")).exists():
        d = json.loads((ROOT / "status" / (name + ".json")).read_text())
        if d["returncode"] == 0:
            log("SKIP_COMPLETED " + name)
            return
    args = [PY, "-u", str(ROOT / "launch_train.py"), "--seq-method", method, "--route", "A", "--config", CFG,
            "--label-from", "keep", "--data", str(DATA), "--name", name, "--seed", str(seed), "--epochs", "150",
            "--patience", "30", "--batch", "16", "--imgsz", "640", "--workers", "4", "--amp", "false"]
    if async_mild:
        args += ["--mm-async-geo-p", "0.25", "--mm-async-geo-translate-px", "1", "2",
                 "--mm-async-geo-rotate-deg", "-0.5", "0.5"]
    last = PROJ / "YOLO26/ResTest" / name / "weights/last.pt"
    if last.exists():
        import torch

        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("epoch", -1) >= 0 and ck.get("optimizer") is not None:
            args += ["--resume"]
            log("RESUME " + name + " checkpoint_epoch=" + str(ck["epoch"]))
        else:
            raise RuntimeError(f"{name}: completed/stripped checkpoint without successful stage marker; inspect before overwrite")
        del ck
    command(name, args, {"PYTHONHASHSEED": str(seed), "SEQ_RUN_ROOT": str(ROOT)})
    assert (last.parent / "best.pt").is_file()


def evaluate(name, mode="clean", split="val"):
    command("eval_" + name + "_" + split + "_" + mode,
            [PY, "-u", str(ROOT / "evaluate.py"), "--name", name, "--split", split, "--mode", mode, "--run", str(ROOT)])


def main():
    for directory in ("logs", "status", "eval"):
        (ROOT / directory).mkdir(exist_ok=True)
    lock = (ROOT / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((DATA.parent / "manifest.json").read_text())
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == manifest["data_sha256"]
    log("START_SEQUENCE_PROTOCOL " + manifest["manifest_sha256"])
    # Validate the bbox-only flip contract before a retry so the same worker error cannot recur.
    if not (ROOT / "status/bbox_flip_smoke.json").exists():
        command("bbox_flip_smoke", [PY, "-u", "-c",
                "import os,sys,json; sys.path.insert(0,os.environ['SEQ_RUN_ROOT']); from seq_data_contract import smoke; print(json.dumps(smoke()))"])
    train("M0_seq_b16_s0")
    train("AsyncMild_seq_b16_s0", async_mild=True)
    for name in ("M0_seq_b16_s0", "AsyncMild_seq_b16_s0"):
        evaluate(name, mode="robust")
    command("M0_size_assign_diagnostic", [PY, "-u", str(ROOT / "diagnose.py"), "--run", str(ROOT)])
    command("candidate_decisions", [PY, "-u", str(ROOT / "decide.py"), "--phase", "diagnose", "--run", str(ROOT)])
    decisions = json.loads((ROOT / "decisions.json").read_text())
    if decisions["scale_v2"]["run"]:
        command("scale_v2_smoke", [PY, "-u", str(ROOT / "smoke_methods.py"), "--method", "scale-v2", "--run", str(ROOT)])
        train("ScaleAssignV2_seq_b16_s0", method="scale-v2")
        evaluate("ScaleAssignV2_seq_b16_s0")
    if decisions["selective_distill"]["run"]:
        command("selective_distill_smoke", [PY, "-u", str(ROOT / "smoke_methods.py"), "--method", "selective-distill", "--run", str(ROOT)])
        train("SelectiveDistillV2_seq_b16_s0", method="selective-distill")
        evaluate("SelectiveDistillV2_seq_b16_s0")
    command("candidate_selection", [PY, "-u", str(ROOT / "decide.py"), "--phase", "select", "--run", str(ROOT)])
    selection = json.loads((ROOT / "selection.json").read_text())
    if selection["run_joint"]:
        train("JointV2_seq_b16_s0", method="joint")
        evaluate("JointV2_seq_b16_s0")
        command("joint_selection", [PY, "-u", str(ROOT / "decide.py"), "--phase", "select", "--run", str(ROOT)])
        selection = json.loads((ROOT / "selection.json").read_text())
    # Always confirm the baseline; candidate seeds are conditional on frozen val gates.
    for seed in (1, 2):
        train(f"M0_seq_b16_s{seed}", seed=seed)
        evaluate(f"M0_seq_b16_s{seed}", mode="robust")
    for candidate in selection["confirm"]:
        for seed in (1, 2):
            name = candidate["prefix"] + f"_b16_s{seed}"
            train(name, seed=seed, method=candidate["method"], async_mild=candidate["async"])
            evaluate(name, mode="robust" if candidate["async"] else "clean")
    command("freeze_finalists", [PY, "-u", str(ROOT / "decide.py"), "--phase", "freeze", "--run", str(ROOT)])
    final = json.loads((ROOT / "finalists.json").read_text())
    for item in final["models"]:
        evaluate(item["name"], mode="robust" if item["async"] else "clean", split="test")
    command("final_summary", [PY, "-u", str(ROOT / "decide.py"), "--phase", "summary", "--run", str(ROOT)])
    write(ROOT / "status" / "current.json", {"state": "complete", "final_summary": str(ROOT / "final_summary.json")})
    log("COMPLETE_SEQUENCE_PROTOCOL")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"QUEUE_STOPPED {type(error).__name__}: {error}")
        raise
