#!/bin/bash
set +e
echo "===== 1) 清理冒烟输出 ====="
D=/3250410011/root/rivermind-data/MutilModel_3485988898/ResTest/_envcheck_S8_smoke
if [ -d "$D" ]; then du -sh "$D"; rm -rf "$D"; echo "已删除 $D"; else echo "无冒烟目录"; fi
echo "ResTest 剩余目录数: $(ls -d /3250410011/root/rivermind-data/MutilModel_3485988898/ResTest/*/ 2>/dev/null | wc -l)"

echo
echo "===== 2) 环境最终快照 ====="
/opt/conda/envs/rivermind/bin/python - <<'PYEOF'
import torch, numpy, cv2, albumentations, timm
print("python      :", __import__("sys").version.split()[0])
print("torch       :", torch.__version__, "| cuda", torch.cuda.is_available(), "| dev", torch.cuda.get_device_name(0))
print("numpy       :", numpy.__version__)
print("cv2         :", cv2.__version__)
print("albumentations:", albumentations.__version__)
print("timm        :", timm.__version__)
PYEOF

echo
echo "===== 3) 路径软链接 ====="
ls -la /root/rivermind-data

echo
echo "===== 4) 环境信息落盘（供复现）====="
{
  echo "# rivermind 训练环境快照  生成于 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "conda env: rivermind  (python 3.10.22)"
  /opt/conda/envs/rivermind/bin/python -m pip freeze | grep -iE '^(torch|torchvision|numpy|opencv|albumentations|timm|einops|thop|scipy|pandas|seaborn|matplotlib|pillow|PyYAML|tqdm|psutil)=='
} > /root/rivermind-data/ENV_SNAPSHOT.txt
cat /root/rivermind-data/ENV_SNAPSHOT.txt
