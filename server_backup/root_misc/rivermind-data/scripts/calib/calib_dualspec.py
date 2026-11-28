# -*- coding: utf-8 -*-
"""双光谱外参标定（清单#2；报告 6.3、13.3 节）。

加热棋盘靶（A3 棋盘贴铝板 + 背面暖贴，温差 5-10 K）在可见光与 256
热像中同时成像，同名角点经 stereoCalibrate 求相对外参 R/t
（以可见光坐标系为基准）。重投影残差需 <= 2 px，否则重新采集。

用法：
    python scripts\\calib\\calib_dualspec.py --rgb_dir calib/rgb --ir_dir calib/ir --out calib/dualspec_extrinsics.yaml
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def detect_paired_corners(rgb_dir: Path, ir_dir: Path, board: tuple, square_mm: float):
    """在两个模态中检测同名棋盘角点，按文件名配对。

    TODO: 可见光 findChessboardCorners；红外 CLAHE 拉伸后检测
    TODO: 两模态角点数不一致的图像对直接剔除，剩余 < 10 对时报错
    """
    raise NotImplementedError


def calibrate_extrinsics(obj_pts, rgb_pts, ir_pts, rgb_K, ir_K, rgb_dist, ir_dist) -> dict:
    """stereoCalibrate 求 R/t，返回 dict(R, t, rms)。

    TODO: FLAG_CALIB_FIX_INTRINSIC 固定各自内参只优化外参
    TODO: rms > 2.0 px 时告警并要求重新采集（报告 13.3 的验收线）
    """
    raise NotImplementedError


def verify_projection(rgb_dir: Path, ir_dir: Path, result: dict, sample_n: int = 5):
    """抽样可视化：把可见光角点投影到红外图上，人工复核配准质量。"""
    raise NotImplementedError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rgb_dir', required=True)
    parser.add_argument('--ir_dir', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == '__main__':
    main()
