#!/bin/bash
# 清理环境自检产生的冒烟输出（保持 ResTest 目录整洁）
set +e
D=/3250410011/root/rivermind-data/MutilModel_3485988898/ResTest/_envcheck_S8_smoke
echo "清理: $D"
du -sh "$D" 2>/dev/null
rm -rf "$D"
echo "已删除。剩余 ResTest 目录："
ls -d /3250410011/root/rivermind-data/MutilModel_3485988898/ResTest/*/ | wc -l
