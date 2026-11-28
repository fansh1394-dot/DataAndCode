#!/bin/bash
# 深挖 ReliabilityAwareFusion 与 args 公平性
set -u
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }

SEP
echo "A. args.yaml 逐字段 diff（N0 vs S3）"
SEP
/opt/conda/bin/python - <<'PY'
import yaml
R="/root/rivermind-data/MutilModel_3485988898/ResTest"
a=yaml.safe_load(open(f"{R}/v2_N0_s0/args.yaml"))
b=yaml.safe_load(open(f"{R}/v2_S3_s0/args.yaml"))
keys=sorted(set(a)|set(b))
diff=[]; same=[]
for k in keys:
    va,vb=a.get(k,"<MISSING>"),b.get(k,"<MISSING>")
    if va!=vb: diff.append((k,va,vb))
    else: same.append((k,va))
print("字段总数=%d  相同=%d  不同=%d" % (len(keys),len(same),len(diff)))
print("\n--- 不同的字段 ---")
for k,va,vb in diff:
    print("  %-20s N0=%-30s S3=%s" % (k,str(va)[:30],str(vb)[:40]))
print("\n--- 关键字段（相同）---")
for k in ["batch","epochs","nbs","lr0","optimizer","amp","seed","close_mosaic","patience","imgsz","data","fraction","cos_lr","momentum","weight_decay","device","workers"]:
    if k in dict(same):
        print("  %-20s = %s" % (k, a.get(k)))
PY

SEP
echo "B. ReliabilityAwareFusion 实现定位"
SEP
grep -rn "class ReliabilityAwareFusion" /root/rivermind-data/MutilModel_3485988898/ultralytics 2>/dev/null
echo
grep -rn "ReliabilityAwareFusion" /root/rivermind-data/MutilModel_3485988898/ultralytics/nn/*.py 2>/dev/null | head -10

SEP
echo "C. 融合模块源码（含 __init__ 与 forward）"
SEP
F=$(grep -rl "class ReliabilityAwareFusion" /root/rivermind-data/MutilModel_3485988898/ultralytics/nn/ 2>/dev/null | head -1)
echo "file=$F"
if [ -n "$F" ]; then
  S=$(grep -n "class ReliabilityAwareFusion" "$F" | head -1 | cut -d: -f1)
  echo "start_line=$S  total=$(wc -l < "$F")"
  END=$((S+120))
  sed -n "${S},${END}p" "$F"
fi

SEP
echo "D. dual_loss.py 融合分支损失聚合（看 fuse_ir 是否与 fuse 共享特征/梯度）"
SEP
DL=/root/rivermind-data/MutilModel_3485988898/ultralytics/nn/mm/dual_loss.py
echo "--- 总行数 ---"; wc -l "$DL"
echo "--- 各分支 loss 加权求和处 ---"
grep -n "branch_weights\|DEFAULT_BRANCH_WEIGHTS\|total_loss\|self.loss\|weight \* \|sum(" "$DL" | head -40

echo
echo "REMOTE_DONE"
