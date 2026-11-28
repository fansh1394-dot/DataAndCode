"""只读观察队列和输出更新；记录心跳与超时提示，不杀进程、不自动重试。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    prior = None
    while True:
        current = ROOT / "status/current.json"
        try:
            state = json.loads(current.read_text())
        except (OSError, ValueError):
            time.sleep(30)
            continue
        if state.get("state") == "complete":
            return
        stage = state.get("stage")
        pid = state.get("pid")
        alive = Path(f"/proc/{pid}").exists() if pid else None
        log = ROOT / "logs" / (str(stage) + ".log")
        now = time.time()
        age = now - log.stat().st_mtime if log.exists() else None
        stagefile = ROOT / "status" / (str(stage) + ".json")
        completed = stagefile.exists() and json.loads(stagefile.read_text()).get("returncode") == 0
        waiting_gpu = state.get("state") == "waiting_gpu"
        warning = "output_unchanged_10min" if not waiting_gpu and age is not None and age > 600 else None
        if alive is False and not completed:
            warning = "stage_process_ended_without_success_marker"
        heartbeat = {"checked_utc": time.strftime("%FT%TZ", time.gmtime()), "stage": stage,
                     "state": state.get("state"),
                     "pid": pid, "process_alive": alive, "log_age_seconds": age,
                     "warning": warning, "policy": "observe_only_no_auto_kill_or_retry"}
        temp = ROOT / "status/heartbeat.tmp"
        temp.write_text(json.dumps(heartbeat, ensure_ascii=False, indent=2))
        temp.replace(ROOT / "status/heartbeat.json")
        if warning and warning != prior:
            print(json.dumps(heartbeat, ensure_ascii=False), flush=True)
        prior = warning
        if alive is False and not completed:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
