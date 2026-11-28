#!/bin/bash
# 检查 N0 既有评测产物的完整结构，确认 S3 终评能否严格同口径对比。
set -u
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }
ROOT=/root/rivermind-data

SEP
echo "1) hard_eval_N0.json 全文"
SEP
cat "$ROOT/logs/hard_eval_N0.json" 2>/dev/null || echo "MISSING"

SEP
echo "2) hard_eval_S3mid.json 全文"
SEP
cat "$ROOT/logs/hard_eval_S3mid.json" 2>/dev/null || echo "MISSING"

SEP
echo "3) N0 评测日志完整输出（去掉进度行）"
SEP
L=$(ls -t "$ROOT/logs"/eval_hard_N0_*.log 2>/dev/null | head -1)
echo "LOG=$L"
tr '\r' '\n' < "$L" 2>/dev/null | grep -avE "已处理 [0-9]+ 批|it/s\]|s/it\]" | tail -70

SEP
echo "4) S3mid 评测日志完整输出"
SEP
L2=$(ls -t "$ROOT/logs"/eval_hard_S3mid_*.log 2>/dev/null | head -1)
echo "LOG=$L2"
tr '\r' '\n' < "$L2" 2>/dev/null | grep -avE "已处理 [0-9]+ 批|it/s\]|s/it\]" | tail -70

SEP
echo "5) labels 目录真实结构（确认标签在哪一层）"
SEP
find "$ROOT/uav_hard_test/labels" -maxdepth 2 -type d 2>/dev/null
echo "--- labels/test 文件数 ---"
ls "$ROOT/uav_hard_test/labels/test" 2>/dev/null | wc -l
echo "--- labels_ir/test 文件数 ---"
ls "$ROOT/uav_hard_test/labels_ir/test" 2>/dev/null | wc -l
echo "--- images/test 文件数 ---"
ls "$ROOT/uav_hard_test/images/test" 2>/dev/null | wc -l
echo "--- images_ir/test 文件数 ---"
ls "$ROOT/uav_hard_test/images_ir/test" 2>/dev/null | wc -l

SEP
echo "6) N0 vs S3 best.pt 结构差异（为何 13MB vs 39MB）"
SEP
/opt/conda/bin/python - <<'PY'
import torch, os
R="/root/rivermind-data/MutilModel_3485988898/ResTest"
for tag in ("v2_N0_s0","v2_S3_s0"):
    p=f"{R}/{tag}/weights/best.pt"
    if not os.path.exists(p):
        print(tag,"MISSING"); continue
    try:
        ck=torch.load(p, map_location="cpu", weights_only=False)
        sd=ck.get("ema") or ck.get("model")
        keys=list(sd.state_dict().keys()) if hasattr(sd,"state_dict") else (list(sd.keys()) if isinstance(sd,dict) else [])
        br=sorted({k.split(".")[-2] for k in keys if "detect" in k})
        print(f"{tag}: size={os.path.getsize(p)} topkeys={list(ck.keys())[:12]}")
        print(f"   n_params={len(keys)}  detect_branches={br}")
        print(f"   epoch={ck.get('epoch')} best_fitness={ck.get('best_fitness')}")
    except Exception as e:
        print(tag,"ERR",e)
PY

echo
echo "REMOTE_DONE"
