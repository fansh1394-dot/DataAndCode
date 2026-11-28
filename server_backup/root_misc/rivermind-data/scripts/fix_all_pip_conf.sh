#!/bin/bash
set -e
CONF='[global]
no-cache-dir = true
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
'
for f in /etc/pip.conf /etc/xdg/pip/pip.conf /root/.pip/pip.conf /root/.config/pip/pip.conf /opt/conda/pip.conf /opt/conda/envs/rivermind/pip.conf; do
  mkdir -p "$(dirname "$f")"
  printf '%s' "$CONF" > "$f"
  echo "overwritten: $f"
done
echo "=== 验证：env python 实际生效的 index ==="
/opt/conda/envs/rivermind/bin/python -m pip config list 2>&1
