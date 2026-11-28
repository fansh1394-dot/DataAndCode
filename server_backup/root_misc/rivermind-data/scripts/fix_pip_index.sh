#!/bin/bash
# 覆盖 NVIDIA 预置 pip 源（pypi.ngc.nvidia.com 在本机 DNS 不可达），
# 统一走清华镜像，避免每次装包 5 次重试。
set -e
CONF='[global]
no-cache-dir = true
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
'
[ -f /opt/conda/pip.conf ] && [ ! -f /opt/conda/pip.conf.bak_nv ] && cp /opt/conda/pip.conf /opt/conda/pip.conf.bak_nv
printf '%s' "$CONF" > /opt/conda/pip.conf
mkdir -p /root/.config/pip
printf '%s' "$CONF" > /root/.config/pip/pip.conf
mkdir -p /opt/conda/envs/rivermind
printf '%s' "$CONF" > /opt/conda/envs/rivermind/pip.conf
echo "=== /opt/conda/pip.conf ==="; cat /opt/conda/pip.conf
echo "=== /opt/conda/envs/rivermind/pip.conf ==="; cat /opt/conda/envs/rivermind/pip.conf
echo "=== pip config debug (env python) ==="
/opt/conda/envs/rivermind/bin/python -m pip config list 2>&1 | head -20
