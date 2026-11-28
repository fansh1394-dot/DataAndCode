#!/bin/bash
set +e
echo "===== 1) 网络与 pip 源可达性 ====="
timeout 20 curl -sI https://pypi.tuna.tsinghua.edu.cn/simple/ 2>&1 | head -3
echo "pypi-tsinghua exit=$?"
timeout 20 curl -sI https://mirrors.aliyun.com/pypi/simple/ 2>&1 | head -3
echo "pypi-aliyun exit=$?"
timeout 20 curl -sI https://download.pytorch.org/whl/cu121 2>&1 | head -3
echo "pytorch-org exit=$?"
echo
echo "===== 2) 已有的 pip 配置 ====="
cat /root/.pip/pip.conf 2>/dev/null || echo "no ~/.pip/pip.conf"
cat /etc/pip.conf 2>/dev/null || echo "no /etc/pip.conf"
cat /opt/conda/.condarc 2>/dev/null | head -20 || echo "no /opt/conda/.condarc"
echo
echo "===== 3) GPU 算力 & 驱动能力 ====="
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv 2>/dev/null || echo "compute_cap not supported by this driver"
echo
echo "===== 4) conda 版本与可用性 ====="
/opt/conda/bin/conda --version
/opt/conda/bin/conda search -c defaults 'python=3.10' 2>&1 | tail -3
echo
echo "===== 5) 磁盘空间（conda 环境将装在 /opt 或 /3250410011）====="
df -h /opt /3250410011 /root 2>/dev/null
echo
echo "===== 6) 项目 utils 里的依赖导入清单（grep import）====="
D=/3250410011/root/rivermind-data/MutilModel_3485988898
grep -rhoE "^\s*(import|from)\s+(timm|einops|mamba_ssm|thop|pandas|seaborn|grad_cam|pytorch_grad_cam|psutil)" "$D/ultralytics" 2>/dev/null | sed 's/^\s*//' | sort -u | head -30
