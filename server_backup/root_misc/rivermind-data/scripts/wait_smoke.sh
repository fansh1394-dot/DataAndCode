#!/bin/bash
# Wait for the N0/S3 smoke matrix to finish, then summarise the outcome.
set -u

LOG="$(ls -t /root/rivermind-data/logs/smoke_v2_N0_S3_*.log 2>/dev/null | head -n 1)"
echo "LOGFILE=${LOG}"

for i in $(seq 1 40); do
    if ! pgrep -f "run_experiment_matrix" >/dev/null 2>&1; then
        echo "PROC_GONE after $((i * 15))s"
        break
    fi
    sleep 15
done

echo "=== RUNNING PROCS ==="
pgrep -af "run_experiment_matrix|train_full.py" || echo "NO_PROC"

echo "=== TAIL 70 ==="
tail -n 70 "${LOG}"

echo "=== DFSC FAIL WARNINGS (expect 0) ==="
grep -c "DFSC 计算失败" "${LOG}" || true

echo "=== DFSC OPEN CONFIRM ==="
grep -n "DFSC 已开启" "${LOG}" || echo "NO_DFSC_OPEN_LINE"

echo "=== ERROR REPORTS ==="
ls -la /root/rivermind-data/MutilModel_3485988898/logs/error_report_*.txt 2>/dev/null || echo "NO_ERROR_REPORT"

echo "=== WEIGHTS ==="
for d in v2_N0_s0 v2_S3_s0; do
    echo "-- ${d} --"
    ls -la "/root/rivermind-data/MutilModel_3485988898/ResTest/${d}/weights" 2>/dev/null || echo "MISSING"
done

echo "=== VALIDATE LAST/BEST ==="
/opt/conda/bin/python - <<'PYEOF' 2>&1 | tail -n 30
import glob, os, zipfile
paths = []
for d in ("v2_N0_s0", "v2_S3_s0"):
    paths += sorted(glob.glob(f"/root/rivermind-data/MutilModel_3485988898/ResTest/{d}/weights/*.pt"))
for p in paths:
    size = os.path.getsize(p)
    ok = "OK"
    keys = ""
    try:
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        keys = ",".join(sorted(k for k in ck.keys() if k in ("modality", "multimodal_config", "prune_info", "x_modality_name", "single_modal_build", "metadata")))
    except Exception as e:
        ok = f"FAIL {type(e).__name__}"
    print(f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)} size={size} load={ok} meta=[{keys}]")
PYEOF

echo "=== RESULTS CSV TAIL ==="
for d in v2_N0_s0 v2_S3_s0; do
    f="/root/rivermind-data/MutilModel_3485988898/ResTest/${d}/results.csv"
    echo "-- ${d} --"
    if [ -f "$f" ]; then
        head -n 1 "$f"
        tail -n 3 "$f"
    else
        echo "MISSING"
    fi
done