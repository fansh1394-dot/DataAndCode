#!/bin/bash
# 最终核对：3 帧出处 + 困难集序列是否 100% 落在 test；S3 实时进度。
set -u
/opt/conda/bin/python - <<'PY'
import json, os, glob
V2="/root/rivermind-data/uav_data_v2"; H="/root/rivermind-data/uav_hard_test"
sus=["20190925_111757_1_9_00780","20190926_102042_1_2_00825","20190925_111757_1_9_00785"]
print("===== 3 帧的全盘出处（完整列表）=====")
for s in sus:
    hits=glob.glob(f"/root/rivermind-data/**/{s}.*", recursive=True)
    print(f"  {s} -> {len(hits)} 个")
    for h in sorted(hits):
        print("     ", h.replace("/root/rivermind-data/",""))
print()
print("===== 该序列在 v2 test 中的帧号范围 vs 缺失帧 =====")
tf=json.load(open(f"{V2}/metadata/test.json",encoding="utf-8"))["frames"]
for seq in ("20190925_111757_1_9","20190926_102042_1_2"):
    idx=sorted(int(k.split("_")[-1]) for k,v in tf.items() if v["sequence"]==seq)
    print(f"  {seq}: test 内 {len(idx)} 帧, 帧号 {idx[0]}..{idx[-1]}")
    miss=[i for i in range(idx[0], idx[-1]+1) if i not in set(idx)]
    print(f"     区间内缺号 {len(miss)} 个: {miss[:20]}")
    for s in sus:
        if s.startswith(seq+"_"):
            print(f"     可疑帧 {s} 帧号={int(s.split('_')[-1])} 在该序列区间内={idx[0] <= int(s.split('_')[-1]) <= idx[-1]}")
print()
print("===== 困难集 43 个序列 与 test 序列集合 的关系 =====")
hk=json.load(open(f"{H}/frame_kinds.json",encoding="utf-8")); hk=next(iter(hk.values()))
hseq={tf[s]["sequence"] for s in hk if s in tf}
tseq={v["sequence"] for v in tf.values()}
print(f"  困难集序列数={len(hseq)}  全部 ⊆ test 序列集合: {hseq <= tseq}")
print(f"  困难集 kind 计数: only_ir={sum(1 for v in hk.values() if v=='only_ir')} only_vis={sum(1 for v in hk.values() if v=='only_vis')}")
PY

echo
echo "===== S3 实时进度 ====="
LOG=$(ls -t /root/rivermind-data/logs/*v2_S3* 2>/dev/null | head -1)
echo "  log=$LOG"
[ -n "$LOG" ] && tr '\r' '\n' < "$LOG" | grep -E "Epoch|GPU_mem|it/s" | tail -4
echo "  rank0 alive: $(kill -0 491229 2>/dev/null && echo YES || echo NO)"
RES=/root/rivermind-data/MutilModel_3485988898/ResTest
ls -l --time-style=+%H:%M:%S "$RES/v2_S3_s0/weights/" 2>/dev/null
