#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "Usage: $0 {LLVIP|M3FD} {stock|center|spatial|match} EPOCHS BATCH_SIZE SEED" >&2
  exit 2
fi
MS2_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MS2_DATASET="$1"
MS2_MODE="$2"
MS2_EPOCHS="$3"
MS2_BATCH="$4"
MS2_SEED="$5"
MS2_RUN_SUFFIX="${MS2_RUN_SUFFIX:-}"
if [[ -n "$MS2_RUN_SUFFIX" && ! "$MS2_RUN_SUFFIX" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "RUN_SUFFIX may contain only letters, digits, underscore, or hyphen" >&2
  exit 2
fi
case "$MS2_DATASET" in
  LLVIP) MS2_DATA=llvip_val.yaml; MS2_STOCK_CFG=models/ssf/LLVIP/yolov5l_share_SSF_FLIR.yaml; MS2_DEFAULT_DATA=data ;;
  M3FD) MS2_DATA=m3fd_val.yaml; MS2_STOCK_CFG=models/ssf/M3FD/yolov5l_share_SSF_M3FD.yaml; MS2_DEFAULT_DATA=data_clean ;;
  *) echo "Unsupported dataset: $MS2_DATASET" >&2; exit 2 ;;
esac
case "$MS2_MODE" in
  stock) MS2_CFG="$MS2_STOCK_CFG" ;;
  center|spatial|match) MS2_CFG="models/p3_variants/${MS2_DATASET,,}_p3_${MS2_MODE}.yaml" ;;
  *) echo "Unsupported variant: $MS2_MODE" >&2; exit 2 ;;
esac
MS2_DIR="$MS2_ROOT/source/RGB-T OD"
export CUDA_HOME="$MS2_ROOT/cuda121"
export PYTHONPATH="$MS2_ROOT/extension:$MS2_ROOT/deps:$MS2_DIR"
export LD_LIBRARY_PATH="$MS2_ROOT/cuda121/lib:/opt/conda/envs/rivermind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$MS2_ROOT/deps/bin:$CUDA_HOME/bin:/opt/conda/envs/rivermind/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
case "$MS2_EPOCHS:$MS2_BATCH:$MS2_SEED" in
  *[!0-9:]*|:*) echo "EPOCHS, BATCH_SIZE, and SEED must be positive integers" >&2; exit 2 ;;
esac
if (( MS2_EPOCHS < 1 || MS2_BATCH < 1 || MS2_SEED < 1 )); then
  echo "EPOCHS, BATCH_SIZE, and SEED must be positive integers" >&2
  exit 2
fi
export MS2_SEED
mkdir -p "$MS2_ROOT/runs/$MS2_DATASET"
cd "$MS2_DIR"
MS2_DATA_ROOT="${MS2_DATA_ROOT:-$MS2_ROOT/$MS2_DEFAULT_DATA}"
MS2_DATA_PATH="$MS2_DATA_ROOT/$MS2_DATASET/$MS2_DATA"
if [[ ! -f "$MS2_DATA_PATH" ]]; then echo "Missing dataset config: $MS2_DATA_PATH" >&2; exit 1; fi
MS2_WEIGHT="$MS2_ROOT/weights/yolov5l.pt"
MS2_SHA=84f0a2d6945dfd65d64b0595ea7b912f6addac32dd23fe77bc3fa6d3c1385f16
printf '%s  %s\n' "$MS2_SHA" "$MS2_WEIGHT" | sha256sum --status --check
MS2_NAME="${MS2_MODE}_seed${MS2_SEED}${MS2_RUN_SUFFIX:+_$MS2_RUN_SUFFIX}"
if [[ -e "$MS2_ROOT/runs/$MS2_DATASET/$MS2_NAME" ]]; then
  echo "Run already exists; set MS2_RUN_SUFFIX to a new value." >&2
  exit 2
fi
exec /opt/conda/envs/rivermind/bin/python -B train.py \
  --weights "$MS2_WEIGHT" --cfg "$MS2_CFG" --data "$MS2_DATA_PATH" \
  --hyp data/hyp.scratch.yaml --epochs "$MS2_EPOCHS" --batch-size "$MS2_BATCH" \
  --img-size 640 640 --device 0 --workers 8 --project "$MS2_ROOT/runs/$MS2_DATASET" \
  --name "$MS2_NAME"
