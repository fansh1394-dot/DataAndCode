#!/usr/bin/env bash
F=/root/rivermind-data/MutilModel_3485988898/train_full.py
echo "=== 关键自定义参数定义 ==="
grep -n -E "safe.augment|pair.policy|label.from|add_argument" "$F" | grep -E "route|label|safe|pair|mask|dfs" | head -40
echo
echo "=== 用法示例(docstring) ==="
sed -n '1,60p' "$F"