# -*- coding: utf-8 -*-
"""可见光相机内参标定（清单#1；报告 6.3、13.3 节）。

棋盘格角点检测 + calibrateCamera，输出内参与畸变系数到 YAML，
供 regis_online / angle_solve / gimbal_servo 使用。

用法（在项目根目录执行）：
    python scripts\\calib\\calib_intrinsics.py --image_dir calib/rgb_board --board 9x6 --square 25 --out calib/rgb_intrinsics.yaml
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def detect_corners(image_dir: Path, board: tuple, square_mm: float):
    """检测棋盘角点，返回 (object_points, image_points, usable_files)。

    TODO: cv2.findChessboardCorners(sub_pix_criteria)，角点数不足 12 张的目录直接报错
    TODO: 红外模态需先 CLAHE 对比度拉伸再检测（另建 ir 入口，本模块可复用）
    """
    raise NotImplementedError


def calibrate(obj_pts, img_pts, image_size: tuple) -> dict:
    """执行标定，返回 dict(K, dist, rvecs, tvecs, rms)。

    TODO: cv2.calibrateCamera；rms > 0.5 px 时打印告警并提示重拍
    """
    raise NotImplementedError


def save_yaml(result: dict, out_path: Path):
    """保存内参 YAML（cv2.FileStorage），键名与 angle_solve 的读取端约定一致。"""
    raise NotImplementedError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--board', default='9x6')
    parser.add_argument('--square', type=float, default=25.0)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == '__main__':
    main()
