#!/bin/bash
# 准备困难子集评测前，先摸清 eval_hard_subset.py 的 CLI 契约 + 当前环境状态。
set -u
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }
ROOT=/root/rivermind-data
RES=$ROOT/MutilModel_3485988898/ResTest

SEP
echo "1) eval_hard_subset.py 的 CLI 契约"
SEP
E=$ROOT/scripts/eval_hard_subset.py
echo "--- 文件 ---"; ls -la "$E" 2>/dev/null; wc -l "$E" 2>/dev/null
echo
echo "--- add_argument ---"
grep -n "add_argument" "$E" 2>/dev/null
echo
echo "--- 头 60 行 docstring ---"
sed -n '1,60p' "$E" 2>/dev/null
echo
echo "--- 输出 JSON 的键结构（grep 关键字） ---"
grep -n "branch_map50_95_ALL\|branch_map50_95_by_group\|json.dump\|\"groups\"\|only_vis\|only_ir\|\"kind\"" "$E" 2>/dev/null | head -40

SEP
echo "2) 当前训练进度与 GPU"
SEP
for d in v2_N0_s0 v2_S3_s0; do
  C="$RES/$d/results.csv"
  if [ -f "$C" ]; then
    echo "[$d] rows=$(($(wc -l < "$C")-1))"
    tail -1 "$C" | cut -c1-160
  else
    echo "[$d] MISSING"
  fi
done
echo
echo "--- 进程 ---"
pgrep -af "train_full.py|run_experiment_matrix" | head -10 || echo "  (无训练进程)"
echo "--- GPU ---"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null
echo "--- 权重 ---"
for d in v2_N0_s0 v2_S3_s0; do
  for w in best last; do
    P="$RES/$d/weights/$w.pt"
    [ -f "$P" ] && stat -c "  %n size=%s mtime=%y" "$P" || echo "  MISSING $P"
  done
done

SEP
echo "3) 困难子集数据与既有评测产物"
SEP
ls -la "$ROOT/uav_hard_test/" 2>/dev/null | head -20
echo "--- data.yaml ---"
cat "$ROOT/uav_hard_test/data.yaml" 2>/dev/null
echo "--- 各目录计数 ---"
for d in images/test labels labels_ir; do
  n=$(ls "$ROOT/uav_hard_test/$d" 2>/dev/null | wc -l)
  echo "  $d: $n"
done
echo
echo "--- 既有 hard_eval JSON ---"
ls -la "$ROOT/logs"/hard_eval_*.json 2>/dev/null || echo "  (无)"
echo "--- 既有 eval_hard 日志 ---"
ls -t "$ROOT/logs"/eval_hard_*.log 2>/dev/null | head -10 || echo "  (无)"

SEP
echo "4) frame_kinds.json / 困难集报告口径"
SEP
echo "--- frame_kinds.json 种类统计 ---"
/opt/conda/bin/python - <<'PY'
import json, collections, os
p="/root/rivermind-data/uav_hard_test/frame_kinds.json"
if os.path.exists(p):
    d=json.load(open(p))
    if isinstance(d,dict):
        print("  type=dict keys_sample=", list(d.keys())[:5], " n=", len(d))
        c=collections.Counter(v if isinstance(v,str) else (v.get("kind") if isinstance(v,dict) else str(v)) for v in d.values())
        print("  kind counts:", dict(c))
    else:
        print("  type=", type(d).__name__, " n=", len(d))
else:
    print("  MISSING", p)
p2="/root/rivermind-data/uav_hard_test/hard_subset_report.json"
if os.path.exists(p2):
    r=json.load(open(p2))
    print("  report keys:", list(r.keys())[:20] if isinstance(r,dict) else type(r).__name__)
    if isinstance(r,dict):
        for k in ("splits","n_frames","n_sequences","groups","kind_stats"):
            if k in r: print("   ",k,"=",str(r[k])[:300])
PY

echo
echo "REMOTE_DONE"
