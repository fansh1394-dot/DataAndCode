#!/bin/bash
# 验证困难子集终评三件套：语法 + 用现有数据(N0 vs S3mid)试跑对比脚本。
# 目的：在启动 15 小时守护之前，先证明 compare_hard_final.sh 逻辑正确、输出可被守护 grep 到。
set -u
ROOT=/root/rivermind-data
L=$ROOT/logs
S=$ROOT/scripts

SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }

echo "########## 1) 三个脚本是否就位 ##########"
for f in watch_s3_final_eval.sh launch_watch_eval.sh compare_hard_final.sh eval_hard.sh compare_hard.sh; do
    if [ -f "$S/$f" ]; then
        echo "  OK   $f  $(stat -c '%s bytes  %y' "$S/$f")"
    else
        echo "  MISS $f"
    fi
done

echo
echo "########## 2) bash -n 语法检查 ##########"
for f in watch_s3_final_eval.sh launch_watch_eval.sh compare_hard_final.sh; do
    if bash -n "$S/$f" 2>/tmp/e_$f; then
        echo "  SYNTAX_OK   $f"
    else
        echo "  SYNTAX_FAIL $f"
        cat /tmp/e_$f
    fi
done

echo
echo "########## 3) python 片段语法检查（内嵌 heredoc） ##########"
# 把两个 heredoc 各自抽出来喂给 python -m py_compile，防止缩进/环境变量写法出错。
/opt/conda/bin/python - "$S/compare_hard_final.sh" <<'PY'
import sys, re, py_compile, tempfile, os
src = open(sys.argv[1], encoding="utf-8").read()
blocks = re.findall(r"<<'PY'\n(.*?)\nPY\n", src, re.S)
print(f"  找到 {len(blocks)} 个 python 片段")
allok = True
for i, b in enumerate(blocks, 1):
    fn = os.path.join(tempfile.gettempdir(), f"cmpfrag_{i}.py")
    open(fn, "w", encoding="utf-8").write(b)
    try:
        py_compile.compile(fn, doraise=True)
        print(f"   片段{i}: COMPILE_OK  ({len(b.splitlines())} 行)")
    except Exception as e:
        allok = False
        print(f"   片段{i}: COMPILE_FAIL -> {e}")
print("  ALL_FRAGMENTS_OK" if allok else "  FRAGMENT_ERRORS")
PY

echo
echo "########## 4) 试跑：compare_hard_final.sh N0 S3mid（用现有数据验证逻辑） ##########"
bash "$S/compare_hard_final.sh" N0 S3mid 2>&1 | tee "$L/_selftest_compare_N0_S3mid.txt" | tail -60

echo
echo "########## 5) 守护脚本依赖的关键词是否出现在试跑输出里 ##########"
# watch_s3_final_eval.sh 收尾时会 grep 这些词，缺了摘要就是空的。
for kw in "核心判定" "融合是否可用" "Δrecall" "ΔmAP"; do
    n=$(grep -ac "$kw" "$L/_selftest_compare_N0_S3mid.txt" 2>/dev/null || echo 0)
    echo "  grep '$kw' -> $n 行"
done

echo
echo "########## 6) 试跑输出的 核心判定 段 ##########"
grep -aE "核心判定|融合是否可用" "$L/_selftest_compare_N0_S3mid.txt" 2>/dev/null

echo
echo "########## 7) 终评目标是否就绪（S3 训练态） ##########"
CSV=$ROOT/MutilModel_3485988898/ResTest/v2_S3_s0/results.csv
echo "  results.csv 行数(含表头)=$(wc -l < "$CSV" 2>/dev/null)"
echo "  训练进程: $(pgrep -f 'train_full.py.*--name v2_S3_s0' | tr '\n' ' ')"
echo "  best.pt: $(stat -c 'size=%s mtime=%y' $ROOT/MutilModel_3485988898/ResTest/v2_S3_s0/weights/best.pt 2>/dev/null)"
[ -f "$L/.watch_S3.pid" ] && echo "  已有守护 pid=$(cat "$L/.watch_S3.pid")" || echo "  尚无守护 pidfile"
echo "  已有 hard_eval_S3.json: $([ -f "$L/hard_eval_S3.json" ] && echo YES || echo NO)"

echo
echo "########## 8) GPU ##########"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null

SEP
echo "VERIFY_DONE"
