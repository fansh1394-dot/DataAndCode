#!/usr/bin/env python3
"""Run registered experiments sequentially with persistent logs and checkpoint resume."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
PROJECT = REPO / "code/project"
PYTHON = "/opt/conda/envs/rivermind/bin/python"
ZONE = timezone(timedelta(hours=8))
CHILD = None


def now():
    return datetime.now(ZONE).isoformat(timespec="seconds")


def atomic_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def stop(signum, frame):
    if CHILD is not None and CHILD.poll() is None:
        os.killpg(CHILD.pid, signal.SIGTERM)
    raise SystemExit(128 + signum)


def free_memory():
    result = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
    ], text=True)
    return int(result.splitlines()[0])


def main():
    global CHILD
    ROOT.joinpath("logs").mkdir(exist_ok=True)
    lock = ROOT.joinpath("queue.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This experiment queue is already running.")
    lock.write(str(os.getpid()) + "\n")
    lock.flush()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    plan = json.loads(ROOT.joinpath("plan.json").read_text(encoding="utf-8"))
    state = {"queue_pid": os.getpid(), "started_at": now(), "completed": [], "status": "running"}
    status_file = ROOT / "status.json"
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(REPO / "code"),
        MM_PROJ=str(PROJECT),
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        NO_ALBUMENTATIONS_UPDATE="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    for job in plan["jobs"]:
        label = job["id"]
        command = [PYTHON, "-u"] + job["args"]
        identity = hashlib.sha256(json.dumps(command).encode()).hexdigest()
        done = ROOT / (label + ".done.json")
        if done.exists():
            previous = json.loads(done.read_text())
            if previous["command_sha256"] != identity:
                raise RuntimeError("Completed job command changed: " + label)
            state["completed"].append(label)
            continue
        state.update(current=label, status="waiting_gpu", updated_at=now(), command=command)
        atomic_json(status_file, state)
        while free_memory() < job.get("free_memory_mib", 18500):
            time.sleep(30)
        if job.get("run_name"):
            output = PROJECT / "YOLO26/ResTest" / job["run_name"]
            checkpoint = output / "weights/last.pt"
            if output.exists():
                if checkpoint.is_file():
                    command.append("--resume")
                elif any(output.iterdir()):
                    raise RuntimeError("Existing incomplete output has no checkpoint: " + str(output))
        log_file = ROOT / "logs" / (label + ".log")
        state.update(current=label, status="running", updated_at=now(), log=str(log_file))
        atomic_json(status_file, state)
        print(now(), "START", label, flush=True)
        with log_file.open("a", encoding="utf-8") as output_log:
            output_log.write("\n" + now() + " " + json.dumps(command) + "\n")
            output_log.flush()
            CHILD = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=output_log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            state["child_pid"] = CHILD.pid
            atomic_json(status_file, state)
            result = CHILD.wait()
        CHILD = None
        state.pop("child_pid", None)
        if result != 0:
            state.update(status="failed", returncode=result, updated_at=now())
            atomic_json(status_file, state)
            print(now(), "FAILED", label, "exit", result, flush=True)
            return result
        for artifact in job.get("expected", []):
            if not (REPO / artifact).is_file():
                state.update(status="failed", error="Missing artifact: " + artifact, updated_at=now())
                atomic_json(status_file, state)
                raise RuntimeError(state["error"])
        atomic_json(done, {"id": label, "finished_at": now(), "command_sha256": identity})
        state["completed"].append(label)
        state.update(updated_at=now())
        atomic_json(status_file, state)
        print(now(), "DONE", label, flush=True)
    state.update(status="complete", current=None, finished_at=now())
    atomic_json(status_file, state)
    print(now(), "ALL COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
