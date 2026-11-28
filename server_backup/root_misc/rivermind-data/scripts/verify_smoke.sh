#!/bin/bash
# Precise post-smoke verification: metadata, loss wiring, val metrics, csv shape.
set -u

LOG="$(ls -t /root/rivermind-data/logs/smoke_v2_N0_S3_*.log 2>/dev/null | head -n 1)"
echo "LOGFILE=${LOG}"

echo "=== KEY WIRING LINES ==="
grep -n "融合颈 RGB 屏蔽\|DualHeadDetectionLoss: nc=\|DualHeadFusionCriterion:\|IR labels\|labels_ir\|dual_labels_configured\|loss_names=\|Validating\|final_eval\|results saved\|optimizer:" "${LOG}" | head -n 60

echo "=== VALIDATION SUMMARY LINES (last 25) ==="
grep -n "all  \|Speed:\|mAP50\|DualHeadDetectionValidator\|per-branch\|fusion_gain" "${LOG}" | tail -n 25

echo "=== NON-BENIGN WARNINGS ==="
grep -n "WARNING\|Traceback\|RuntimeError\|Error" "${LOG}" \
  | grep -v "FutureWarning\|UserWarning\|warnings.warn\|albumentations\|deterministic\|warn_only\|fuse_ir 头\|报数注意" \
  | head -n 30

echo "=== CSV SHAPE ==="
for d in v2_N0_s0 v2_S3_s0; do
    f="/root/rivermind-data/MutilModel_3485988898/ResTest/${d}/results.csv"
    echo "-- ${d} --"
    if [ -f "$f" ]; then
        echo "lines=$(wc -l < "$f") cols=$(head -n 1 "$f" | awk -F, '{print NF}')"
        echo "epoch column values: $(tail -n +2 "$f" | cut -d, -f1 | tr '\n' ' ')"
    else
        echo "MISSING"
    fi
done

echo "=== CKPT VALIDATE (PYTHONPATH fixed) ==="
cd /root/rivermind-data/MutilModel_3485988898 || exit 1
/opt/conda/bin/python - <<'PYEOF' 2>&1 | tail -n 20
import glob, os, torch
for d in ("v2_N0_s0", "v2_S3_s0"):
    for p in sorted(glob.glob(f"/root/rivermind-data/MutilModel_3485988898/ResTest/{d}/weights/*.pt")):
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            meta = ck.get("metadata", {}) or {}
            ema = ck.get("ema")
            head = ema.model[-1] if (ema is not None and hasattr(ema, "model")) else None
            print(f"{d}/{os.path.basename(p)} OK modality={ck.get('modality')!r} "
                  f"x_mod={meta.get('x_modality_name')!r} smb={'single_modal_build' in ck} "
                  f"mc={'multimodal_config' in ck} head={type(head).__name__}")
        except Exception as e:
            print(f"{d}/{os.path.basename(p)} FAIL {type(e).__name__}: {e}")
PYEOF