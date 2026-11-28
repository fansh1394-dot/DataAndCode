#!/bin/bash
# 校验 results.csv 的 time 列语义（累计 or 单轮），据此算准 ETA，
# 确认守护脚本 MAX_WAIT_H=20 是否够用（不够就得调大，否则会静默超时退出不评测）。
set -u
R=/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }

echo "########## 1) 表头 ##########"
head -1 "$R/results.csv"

echo
echo "########## 2) 前 5 轮 / 后 5 轮的 epoch 与 time ##########"
echo "  epoch,time 前5:"
sed -n '2,6p' "$R/results.csv" | cut -d, -f1,2 | sed 's/^/    /'
echo "  epoch,time 后5:"
tail -5 "$R/results.csv" | cut -d, -f1,2 | sed 's/^/    /'

echo
echo "########## 3) 语义判定与 ETA ##########"
/opt/conda/bin/python - "$R/results.csv" <<'PY'
import sys, csv, os
fn = sys.argv[1]
rows = list(csv.DictReader(open(fn, encoding="utf-8")))
n = len(rows)
tk = next((k for k in rows[0] if k.strip().lower() == "time"), None)
t = [float(r[tk]) for r in rows if r.get(tk)]
print(f"  完成轮数={n}  time首={t[0]:.1f}  time末={t[-1]:.1f}")

# 累计语义：time 单调递增且末值 >> 单轮耗时
mono = all(t[i] <= t[i+1] + 1e-6 for i in range(len(t)-1))
per_via_cum = t[-1] / n
diffs = [t[i+1] - t[i] for i in range(len(t)-1)]
per_via_diff = sum(diffs[-5:]) / min(5, len(diffs))
print(f"  单调递增={mono}")
print(f"  若按累计算单轮: {per_via_cum:.1f}s ({per_via_cum/60:.2f} min)")
print(f"  若按逐轮差算单轮: {per_via_diff:.1f}s ({per_via_diff/60:.2f} min)")
print(f"  两法比值 = {per_via_cum/per_via_diff:.2f}  (≈{n} 说明 time 是累计)")
print()
if mono and per_via_cum < per_via_diff / 5:
    per = per_via_cum
    kind = "累计(自训练开始)"
else:
    per = per_via_diff
    kind = "单轮"
print(f"  => 判定 time 列为: {kind}；真实单轮耗时 ≈ {per:.1f}s = {per/60:.2f} min")
left = 100 - n
eta = left * per / 3600
print(f"  剩余 {left} 轮 -> ETA = {eta:.2f} 小时")
print(f"  守护 MAX_WAIT_H=20 是否够: {'够' if eta < 18 else '偏紧/不够，应调大'}")

# 也报一下真实墙钟：文件 mtime - 首行时间不可得，用目录创建时间粗算
import time, glob
st = os.stat(fn)
print(f"  results.csv mtime = {time.strftime('%F %T', time.localtime(st.st_mtime))}")
PY

echo
echo "########## 4) 目录创建时间与已耗时 ##########"
echo "  args.yaml(训练启动) mtime: $(stat -c %y "$R/args.yaml")"
echo "  当前时间               : $(date '+%F %T')"
/opt/conda/bin/python - <<'PY'
import os, time
a = os.stat("/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0/args.yaml").st_mtime
now = time.time()
el = (now - a) / 3600
print(f"  已运行墙钟 ≈ {el:.2f} 小时，完成 30 轮 -> 单轮 ≈ {el*3600/30:.1f}s")
print(f"  剩余 70 轮 ETA ≈ {70*el*3600/30/3600:.2f} 小时")
PY

SEP
echo "ETA_CHECK_DONE"
