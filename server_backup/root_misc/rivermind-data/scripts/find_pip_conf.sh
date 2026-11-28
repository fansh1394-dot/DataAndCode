#!/bin/bash
for f in /etc/pip.conf /etc/xdg/pip/pip.conf /root/.pip/pip.conf /root/.config/pip/pip.conf /opt/conda/pip.conf /opt/conda/envs/rivermind/pip.conf; do
  echo "### $f"
  cat "$f" 2>/dev/null || echo "(none)"
done
echo "### PIP env vars ###"
env | grep -i '^PIP' || echo "(none)"
echo "### find all pip.conf ###"
find / -name 'pip.conf' -not -path '*/site-packages/*' 2>/dev/null
