#!/bin/bash
# 追查困难子集中 3 个"不在 test metadata"的帧，并核对 kind 命名差异；顺带报训练进度。
set -u
V2=/root/rivermind-data/uav_data_v2
H=/root/rivermind-data/uav_hard_test
/opt/conda/bin/python - <<'PY'
import json, os, glob
V2 = "/root/rivermind-data/uav_data_v2"
H  = "/root/rivermind-data/uav_hard_test"
sus = ["20190925_111757_1_9_00780", "20190926_102042_1_2_00825", "20190925_111757_1_9_00785"]

meta = {sp: json.load(open(f"{V2}/metadata/{sp}.json", encoding="utf-8"))["frames"]
        for sp in ("train", "val", "test")}

print("===== 3 个可疑帧的存在性 =====")
for s in sus:
    row = []
    for sp in ("train", "val", "test"):
        row.append(f"{sp}={'Y' if s in meta[sp] else 'N'}")
    p_rgb = glob.glob(f"{V2}/images/*/{s}.jpg")
    p_ir  = glob.glob(f"{V2}/images_ir/*/{s}.jpg")
    in_hard = os.path.exists(f"{H}/images/test/{s}.jpg")
    print(f"  {s}: {' '.join(row)} | v2图={'Y' if p_rgb else 'N'}({len(p_rgb)}) v2红外={'Y' if p_ir else 'N'}({len(p_ir)}) 困难集内={'Y' if in_hard else 'N'}")

    # 找同序列前缀帧，看是否存在
    base = "_".join(s.split("_")[:4])
    hits = []
    for sp in ("train", "val", "test"):
        same = [k for k in meta[sp] if k.startswith(base + "_")]
        if same:
            hits.append(f"{sp}:{len(same)}帧(seq={meta[sp][same[0]]['sequence']})")
    print(f"      同序列前缀 {base}_ -> {hits if hits else '任何划分都没有该序列'}")

print()
print("===== kind 命名差异核对（hard only_vis vs meta） =====")
hk = json.load(open(f"{H}/frame_kinds.json", encoding="utf-8"))
hk = next(iter(hk.values()))
mism = {}
for k, v in hk.items():
    if k in meta["test"]:
        m = meta["test"][k]["kind"]
        if m != v:
            mism.setdefault((v, m), 0)
            mism[(v, m)] += 1
print("  映射统计 (hard_kind -> meta_kind):", {f"{a}->{b}": c for (a, b), c in mism.items()})

# 困难集内部 kind 计数
from collections import Counter
print("  困难集 kind 分布:", dict(Counter(hk.values())))
print("  其中 kind=both 的帧是否在 test:", sum(1 for k, v in hk.items() if v == "both" and k in meta["test"]), "/", sum(1 for v in hk.values() if v == "both"))
PY

echo
echo "===== S3 训练进度 ====="
RES=/root/rivermind-data/MutilModel_3485988898/ResTest
for n in v2_S3_s0 v2_N0_s0; do
  f=$RES/$n/results.csv
  if [ -f "$f" ]; then
    rows=$(( $(wc -l < "$f") - 1 ))
    echo "  $n epoch行数=$rows"
  fi
done
echo "  rank0 alive: $(kill -0 491229 2>/dev/null && echo YES || echo NO)"
LOG=$(ls -t /root/rivermind-data/logs/*v2_S3* 2>/dev/null | head -1)
[ -n "$LOG" ] && { echo "  最新S3日志: $LOG"; tr '\r' '\n' < "$LOG" | grep -E "^ *[0-9]+/100" | tail -3; }
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | head -5
