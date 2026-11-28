#!/bin/bash
# 为「S3 若不及 N0 该怎么调」做归因取证：
#  A. 两次实验 args 关键字段（公平性基线）
#  B. 各分支损失逐项 + 求和（S3 多一个 fuse_ir 损失项，是否污染对比）
#  C. -reliable YAML 与基线 YAML 的结构差异
#  D. 代码里可靠性门控 / 融合损失权重 / 分支损失聚合方式
set -u
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }

SEP
echo "A. args 关键字段对比"
SEP
for d in v2_N0_s0 v2_S3_s0; do
  A=/root/rivermind-data/MutilModel_3485988898/ResTest/$d/args.yaml
  echo "----- $d -----"
  grep -E "^(model|batch|epochs|imgsz|nbs|lr0|optimizer|amp|seed|close_mosaic|patience|workers|device|pretrained|data|name|fraction|cos_lr|warmup_epochs|momentum|weight_decay|multi_scale|rect|mosaic|mixup|copy_paste|scale|degrees|translate|fliplr|hsv_h|hsv_s|hsv_v):" "$A" 2>/dev/null || echo "  (args.yaml 不可读)"
done

SEP
echo "B. 分支损失逐项 + 求和（看 S3 多出的 fuse_ir 项占比）"
SEP
/opt/conda/bin/python - <<'PY'
import csv
R = "/root/rivermind-data/MutilModel_3485988898/ResTest"
CSV = {"N0": f"{R}/v2_N0_s0/results.csv", "S3": f"{R}/v2_S3_s0/results.csv"}
def load(p):
    with open(p) as f:
        rd = csv.DictReader(f)
        return [{k.strip(): (v.strip() if v is not None else "") for k, v in r.items()} for r in rd]
def fv(row, col):
    try: return float(row[col])
    except Exception: return None

for tag, p in CSV.items():
    rows = load(p)
    tr = [c for c in rows[0].keys() if c.startswith("train/")]
    print("\n----- %s  train/* 列 (%d 个) -----" % (tag, len(tr)))
    for c in tr: print("   ", c)
    last = int(float(rows[-1]["epoch"]))
    r = [x for x in rows if int(float(x["epoch"])) == last][0]
    print("  最后一轮 ep%d:" % last)
    tot_all = 0.0; per_branch = {}
    for c in tr:
        v = fv(r, c)
        if v is None: continue
        print("     %-32s = %.5f" % (c, v))
        tot_all += v
        parts = c.replace("train/", "").replace("_loss", "").rsplit("_", 1)
        if len(parts) == 2:
            per_branch.setdefault(parts[1], {})[parts[0]] = v
    print("     全部损失项求和 = %.5f" % tot_all)
    for b, d in per_branch.items():
        print("     分支 %-8s 合计 = %.5f   (box=%.5f cls=%.5f dfl=%.5f)" % (
            b, sum(d.values()), d.get("box", float("nan")), d.get("cls", float("nan")), d.get("dfl", float("nan"))))

# 同轮次逐项对齐
print("\n----- 同轮次逐项对齐（ep1/10/20/最后） -----")
N0, S3 = load(CSV["N0"]), load(CSV["S3"])
n0 = {int(float(r["epoch"])): r for r in N0}
s3 = {int(float(r["epoch"])): r for r in S3}
s3last = max(s3)
for e in [1, 10, 20, s3last]:
    if e not in n0 or e not in s3: continue
    print("  ep%d:" % e)
    for comp in ["box", "cls", "dfl"]:
        print("     %s_loss: N0 rgb=%.4f ir=%.4f fuse=%.4f | S3 rgb=%.4f ir=%.4f fuse=%.4f fuse_ir=%.4f" % (
            comp,
            fv(n0[e], f"train/{comp}_loss_rgb"), fv(n0[e], f"train/{comp}_loss_ir"), fv(n0[e], f"train/{comp}_loss_fuse"),
            fv(s3[e], f"train/{comp}_loss_rgb"), fv(s3[e], f"train/{comp}_loss_ir"), fv(s3[e], f"train/{comp}_loss_fuse"),
            fv(s3[e], f"train/{comp}_loss_fuse_ir")))
PY

SEP
echo "C. 模型 YAML 结构差异"
SEP
CFGDIR=/root/rivermind-data/MutilModel_3485988898/ultralytics/cfg/models
echo "--- 找 yolo11n-mm-dual-fusion* ---"
find "$CFGDIR" -name "*dual-fusion*" 2>/dev/null
echo
echo "--- YAML_A: yolo11n-mm-dual-fusion.yaml (tail 40) ---"
tail -40 "$CFGDIR/yolo11n-mm-dual-fusion.yaml" 2>/dev/null
echo
echo "--- YAML_B: reliable 变体 (tail 60) ---"
F=$(find "$CFGDIR" -name "yolo11n-mm-dual-fusion-reliable.yaml" 2>/dev/null | head -1)
echo "file=$F"
tail -60 "$F" 2>/dev/null
echo
echo "--- diff ---"
diff "$CFGDIR/yolo11n-mm-dual-fusion.yaml" "$F" 2>/dev/null

SEP
echo "D. 可靠性门控 / 融合损失权重 / 分支损失聚合 代码取证"
SEP
MM=/root/rivermind-data/MutilModel_3485988898/ultralytics/nn/mm
echo "--- D1. 融合损失如何聚合（各分支 loss 加权求和？） ---"
grep -rn "fuse_ir\|loss_fuse\|_loss_rgb\|reliable" "$MM/criterion"*.py "$MM"/*.py 2>/dev/null | grep -i "loss\|lambda\|weight\|gain" | head -40
echo
echo "--- D2. reliable / gate / reliability 关键字全仓 ---"
grep -rln "reliability\|reliable\|gate" /root/rivermind-data/MutilModel_3485988898/ultralytics 2>/dev/null | head -20
echo
echo "--- D3. 训练损失聚合点 ---"
grep -rn "box_loss\|cls_loss\|dfl_loss" "$MM" --include=*.py 2>/dev/null | head -40
echo
echo "--- D4. fuse_ir 损失权重配置 ---"
grep -rn "fuse_ir" "$MM" --include=*.py 2>/dev/null | head -40

echo
echo "REMOTE_DONE"
