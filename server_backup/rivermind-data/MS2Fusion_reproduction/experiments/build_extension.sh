#!/usr/bin/env bash
set -euo pipefail
MS2_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MS2_PYTHON="${MS2_PYTHON:-/opt/conda/envs/rivermind/bin/python}"
export CUDA_HOME="$MS2_ROOT/cuda121"
export PYTHONPATH="$MS2_ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$MS2_ROOT/deps/bin:$CUDA_HOME/bin:$(dirname -- "$MS2_PYTHON"):$PATH"
export MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST=8.9
export MS2_CUDA_ARCH=89
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
if ! test -f "$CUDA_HOME/include/nv/target"; then
  ms2_cccl="$MS2_ROOT/cuda_cccl-12.1.109-0.tar.bz2"
  curl -fsSL --retry 1 --max-time 60 \
    https://conda.anaconda.org/nvidia/label/cuda-12.1.1/linux-64/cuda-cccl-12.1.109-0.tar.bz2 \
    -o "$ms2_cccl"
  tar -xjf "$ms2_cccl" -C "$CUDA_HOME" include
  rm -f -- "$ms2_cccl"
fi
MS2_NVIDIA_INCLUDE="$($MS2_PYTHON -B -c 'import pathlib,site; print(":".join(str(p) for d in site.getsitepackages() for p in pathlib.Path(d).glob("nvidia/*/include")))')"
export CPATH="$CUDA_HOME/include:$MS2_NVIDIA_INCLUDE${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$MS2_PYTHON" -B - "$MS2_ROOT" <<'PY'
import os
from pathlib import Path
import sys
root = Path(sys.argv[1])
setup = root / "source/RGB-T OD/models/selective_scan/setup.py"
text = setup.read_text()
marker = '    # HACK: The compiler flag -D_GLIBCXX_USE_CXX11_ABI'
arch = os.environ['MS2_CUDA_ARCH']
addition = f'    cc_flag = ["-gencode", "arch=compute_{arch},code=sm_{arch}"]  # MS2 reproduction GPU target\n\n'
if addition not in text:
    if text.count(marker) != 1:
        raise SystemExit('Cannot locate the expected selective_scan build options')
    setup.write_text(text.replace(marker, addition + marker, 1))
PY
cd "$MS2_ROOT/source/RGB-T OD/models/selective_scan"
"$MS2_PYTHON" -B -m pip --isolated --disable-pip-version-check install \
  --no-compile --no-cache-dir --no-build-isolation --no-deps \
  --target "$MS2_ROOT/extension" .
PYTHONPATH="$MS2_ROOT/extension:$PYTHONPATH" "$MS2_PYTHON" -B -c \
  'import torch, selective_scan_cuda_core; print(torch.__version__, selective_scan_cuda_core.__file__)'
