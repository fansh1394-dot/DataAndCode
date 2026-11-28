#!/bin/bash
# 诊断：为什么 D 节的日志解析说 MISSING，而 A/B 节能读到日志。
set -u
L=/root/rivermind-data/logs
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }

echo "########## 1) logs 目录里 eval_hard_* 文件 ##########"
ls -la "$L"/eval_hard_* 2>/dev/null

echo
echo "########## 2) shell 侧 newest('N0') 和 newest('S3mid') ##########"
echo "N0   -> $(ls -t "$L"/eval_hard_N0_*.log 2>/dev/null | head -1)"
echo "S3mid-> $(ls -t "$L"/eval_hard_S3mid_*.log 2>/dev/null | head -1)"

echo
echo "########## 3) python 侧 glob 实测 ##########"
/opt/conda/bin/python - <<'PY'
import glob, os
L = "/root/rivermind-data/logs"
print("  all eval_hard_*:", sorted(glob.glob(f"{L}/eval_hard_*")))
for tag in ("N0", "S3mid"):
    g = sorted(glob.glob(f"{L}/eval_hard_{tag}_*.log"), key=os.path.getmtime)
    print(f"  glob N0-style {tag}: {g}")
PY

echo
echo "########## 4) 自测输出里 A/B 节到底有没有内容 ##########"
F=$L/_selftest_compare_N0_S3mid.txt
if [ -f "$F" ]; then
    echo "  文件行数=$(wc -l < "$F")"
    echo "  --- 含 'ALOG=' / 'BLOG=' 的行 ---"
    grep -an "LOG=" "$F"
    echo "  --- 第 1..40 行 ---"
    sed -n '1,40p' "$F"
else
    echo "  自测输出文件不存在"
fi

echo
echo "########## 5) 日志文件真身：前 30 行 ##########"
for f in $(ls -t "$L"/eval_hard_*.log 2>/dev/null | head -2); do
    echo "--- $f ($(stat -c %s "$f") bytes) ---"
    tr '\r' '\n' < "$f" | head -30
    echo
done

SEP
echo "DIAG_DONE"
