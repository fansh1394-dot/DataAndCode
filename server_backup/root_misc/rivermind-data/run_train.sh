#!/bin/bash
cd /root/rivermind-data/MutilModel_3485988898
/opt/conda/bin/python train_full.py --route A --config dual-fusion --label-from keep --data /root/rivermind-data/uav_data/data.yaml --epochs 150 --batch 48 --imgsz 640 --workers 8 --device 0 --cache none --mm-dfs-weight 0.5 --name abl_A0-2_dual_head_dfs
