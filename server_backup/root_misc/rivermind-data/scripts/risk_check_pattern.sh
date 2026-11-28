#!/bin/bash
# 关键风险校验：watch_s3_final_eval.sh 用
#     pgrep -f "train_full.py.*--name v2_S3_s0"
# 判断训练是否存活。若这个模式匹配不到真实进程，守护会误判"训练已死"，
# 立刻拿半成品 best.pt 去评测。必须先用真实 cmdline 验证模式。
set -u
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }

echo "########## 1) 所有含 train_full.py 的进程真实 cmdline ##########"
for p in $(pgrep -f "train_full.py" 2>/dev/null); do
    echo "--- pid=$p ---"
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null
    echo
done

echo
echo "########## 2) 目标模式实测匹配 ##########"
PAT='train_full.py.*--name v2_S3_s0'
echo "  模式: $PAT"
HIT=$(pgrep -f "$PAT" 2>/dev/null | tr '\n' ' ')
echo "  命中 pid: ${HIT:-（无）}"
echo "  命中数: $(pgrep -cf "$PAT" 2>/dev/null || echo 0)"
echo "  -> tr_alive 会返回: $([ -n "$HIT" ] && echo TRUE存活 || echo FALSE已死)"

echo
echo "########## 3) 宽松模式对照（万一 --name 写法不同） ##########"
for pat in "train_full.py" "v2_S3_s0" "train_full.py.*v2_S3_s0" "--name" ; do
    echo "  '$pat' -> $(pgrep -cf "$pat" 2>/dev/null || echo 0) 个"
done

echo
echo "########## 4) --name 参数在 cmdline 里的实际写法 ##########"
for p in $(pgrep -f "train_full.py" 2>/dev/null | head -3); do
    echo "--- pid=$p ---"
    tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | grep -nA1 -E '^--name$|^--project$|^--epochs$' || echo "  (未找到)"
done

echo
echo "########## 5) eval_hard.sh 的幂等守卫模式是否也会误伤 ##########"
echo "  eval_hard_subset.py 现存进程: $(pgrep -cf 'eval_hard_subset.py' 2>/dev/null || echo 0)"

echo
echo "########## 6) S3 目录与 results.csv 现状 ##########"
R=/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0
ls -la "$R" 2>/dev/null | head -20
echo "  epochs 列尾值: $(tail -1 "$R/results.csv" 2>/dev/null | cut -d, -f1-2)"

echo
echo "########## 7) 单轮耗时估算（取最近 5 轮时间差） ##########"
/opt/conda/bin/python - "$R/results.csv" <<'PY'
import sys, csv, os
fn = sys.argv[1]
if not os.path.exists(fn):
    print("  results.csv 不存在"); raise SystemExit
rows = list(csv.DictReader(open(fn, encoding="utf-8")))
n = len(rows)
print(f"  已完成 {n} 轮")
tk = next((k for k in rows[0] if k.strip().lower() in ("time","epoch_time")), None)
if tk:
    t = [float(r[tk]) for r in rows if r.get(tk)]
    if len(t) >= 5:
        avg = sum(t[-5:]) / 5
        print(f"  最近5轮平均单轮耗时 = {avg:.1f}s ({avg/60:.2f} min)")
        left = 100 - n
        print(f"  剩余 {left} 轮 -> 预计 {left*avg/3600:.1f} 小时")
else:
    print("  未找到 time 列:", list(rows[0])[:8])
PY

echo
echo "########## 8) 守护相关路径可写性 ##########"
L=/root/rivermind-data/logs
touch "$L/.write_test" && echo "  logs 可写 OK" && rm -f "$L/.write_test"
echo "  磁盘: $(df -h /root/rivermind-data | tail -1)"

SEP
echo "RISK_CHECK_DONE"
