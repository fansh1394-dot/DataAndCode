#!/bin/bash
# Print the full traceback regions from the smoke log for diagnosis.
set -u

LOG="$(ls -t /root/rivermind-data/logs/smoke_v2_N0_S3_*.log 2>/dev/null | head -n 1)"
echo "LOGFILE=${LOG}"

echo "########## REGION: lines 180-270 ##########"
sed -n '180,270p' "${LOG}"

echo "########## ERROR REPORT ##########"
ERR="$(ls -t /root/rivermind-data/MutilModel_3485988898/logs/error_report_*.txt 2>/dev/null | head -n 1)"
echo "ERRORREPORT=${ERR}"
if [ -n "${ERR}" ]; then
    sed -n '1,120p' "${ERR}"
fi
