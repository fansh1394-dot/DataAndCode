#!/bin/bash
# 清空持久卷上的回收站，为完整 v2 数据集导出腾空间。
#
# 回收站里主要是 3rd_Anti-UAV_train_val.zip（~34GB），它是 Anti-UAV300 解压前的原始压缩包，
# 解压产物仍在 /root/rivermind-data/Anti-UAV300，因此删除压缩包不会丢数据。
# 但删除不可逆，所以先验证解压产物确实完整，再动手；不满足条件就中止并原样保留回收站。
#
# 用法: bash clear_trash.sh [--force]
set -u

ROOT=/root/rivermind-data
SRC="${ROOT}/Anti-UAV300"
TRASH="${ROOT}/.Trash-0"
FORCE="${1:-}"

echo "=== BEFORE ==="
df -h "${ROOT}" | tail -n 1
du -sh "${TRASH}" 2>/dev/null || echo "trash: absent"

if [ ! -d "${TRASH}" ]; then
    echo "TRASH_ALREADY_EMPTY"
    exit 0
fi

# 闸门：解压产物必须存在且有足够多的文件，否则拒绝删除压缩包（它可能是唯一副本）
if [ ! -d "${SRC}" ]; then
    echo "ABORT: ${SRC} 不存在，回收站里可能是唯一的数据副本，不删除。"
    exit 2
fi
N_FILES=$(find "${SRC}" -type f 2>/dev/null | wc -l)
N_SEQ=$(find "${SRC}" -maxdepth 2 -type d 2>/dev/null | wc -l)
echo "Anti-UAV300: files=${N_FILES} dirs=${N_SEQ}"
if [ "${N_FILES}" -lt 1000 ] && [ "${FORCE}" != "--force" ]; then
    echo "ABORT: Anti-UAV300 文件数异常偏少（${N_FILES}），疑似解压不完整。"
    echo "       确认无误后可用: bash clear_trash.sh --force"
    exit 3
fi

echo "=== DELETING ==="
ls -la "${TRASH}/files" 2>/dev/null
rm -rf "${TRASH}/files"
rm -rf "${TRASH}/info"
mkdir -p "${TRASH}/files" "${TRASH}/info"
chmod 700 "${TRASH}/files" "${TRASH}/info"

echo "=== AFTER ==="
df -h "${ROOT}" | tail -n 1
du -sh "${TRASH}" 2>/dev/null || echo "trash: absent"
echo "TRASH_CLEARED"