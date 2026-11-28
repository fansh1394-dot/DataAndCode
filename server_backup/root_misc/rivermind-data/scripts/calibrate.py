# -*- coding: utf-8 -*-
"""低小慢双光谱简化标定流程（三步）
1) calibrateCamera：广角/长焦可见光内参（各一次）；
2) findHomography：红外->长焦单应，近/远两档各拟合一次；
3) 云台零位与复核（记录 dev_id 与指向延迟，扫描复核残差）。

用法：
  python calibrate.py chess --focal wide/telo     # 用棋盘图标内参
  python calibrate.py pair --ir img_ir --vis img_vis --near  # 单应拟合
  python calibrate.py gimbal --pan0 --tilt0 --latency-ms 100
产物存 scripts/calib/ 下：K_wide.npz / K_telo.npz / H_near.npz / H_far.npz
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

CALIB_DIR = os.path.join(os.path.dirname(__file__), "calib")
PATTERN = (8, 6)  # 棋盘内角点数，按你打印的棋盘调整
SQUARE = 0.025  # 棋盘格边长(米)，按你打印的棋盘 A3 尺寸换算


def _ensure_dir():
    os.makedirs(CALIB_DIR, exist_ok=True)


# ---------------- 步骤① 可见光内参 ----------------
def calibrate_intrinsic(images_glob: str, key: str):
    _ensure_dir()
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.indices(PATTERN).T * SQUARE
    obj_points, img_points = [], []
    files = sorted(glob.glob(images_glob))
    if len(files) < 9:
        sys.exit(f"棋盘图不足，需 >=9 张，当前 {len(files)}。")
    gray0 = None
    used = 0
    for f in files:
        img = cv2.imread(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if gray0 is None:
            gray0 = gray
        ok, corners = cv2.findChessboardCorners(gray, PATTERN)
        if ok:
            c2 = cv2.cornerSubPix(
                gray, corners, (5, 5), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            img_points.append(c2)
            obj_points.append(objp)
            used += 1
    print(f"成功检测 {used}/{len(files)} 张棋盘。")
    if used < 9:
        sys.exit("可用棋盘图 <9 张，请重拍不同姿态场景。")
    ret, K, D, *_ = cv2.calibrateCamera(obj_points, img_points, gray0.shape[::-1], None, None)
    np.savez(os.path.join(CALIB_DIR, f"K_{key}.npz"),
             K=K, D=D, rms=float(ret), resolution=gray0.shape[::-1])
    print(f"[{key}] 内参 RMS={ret:.4f} px, K=\n{K}\n 已存 K_{key}.npz")


# ---------------- 步骤② 双谱对齐：共轭点单应拟合 ----------------
def fit_homography(ir_path: str, vis_path: str, key: str, pts_ir=None, pts_vis=None):
    """pts_ir/pts_vis 传 None 时，从标准 keypoints 目录读取同名 .npy；
    也可直接把人工采集的坐标对作为 Nx2 数组传入。"""
    _ensure_dir()
    ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
    vis = cv2.imread(vis_path)  # 长焦可见光（彩色，仅用于人工观察）
    if pts_ir is None:
        p = os.path.join(CALIB_DIR, f"{key}_pts_ir.npy")
        pts_ir = np.load(p)
    if pts_vis is None:
        p = os.path.join(CALIB_DIR, f"{key}_pts_vis.npy")
        pts_vis = np.load(p)
    pts_ir = np.asarray(pts_ir, np.float32)
    pts_vis = np.asarray(pts_vis, np.float32)
    if len(pts_ir) < 8:
        sys.exit(f"共轭点 <8 对，当前 {len(pts_ir)}。需采集 >=8 对且分布全画面。")

    # 鼠标点选工具：在红外图上点选、再在长焦图上对应点选同一物理点
    clicked_ir, clicked_vis = _collect_manually(ir, vis) if len(pts_ir) == 0 else (None, None)
    if clicked_ir is not None:
        pts_ir, pts_vis = clicked_ir, clicked_vis

    H, mask = cv2.findHomography(pts_ir, pts_vis, cv2.RANSAC, 3.0)
    if H is None:
        sys.exit("findHomography 失败，请检查点对数量与分布。")
    proj = cv2.perspectiveTransform(pts_ir[None], H)[0]
    rmse = float(np.sqrt(np.mean(np.sum((proj - pts_vis) ** 2, axis=1))))
    inliers = int(mask.sum())
    print(f"[{key}] 单应拟合完成：inliers={inliers}/{len(pts_ir)}, 重投影 RMSE={rmse:.3f} px")
    if rmse > 2.0:
        print(f"  !! RMSE {rmse:.3f}px > 2px 门槛，请核对共轭点或重建部分点对。")
    else:
        print(f"  RMSE <=2px，验收通过。")
    np.savez(os.path.join(CALIB_DIR, f"H_{key}.npz"), H=H, rmse=rmse, inliers=inliers)


def _collect_manually(ir_gray, vis_bgr):
    """极简人工取点：先后按住两张图窗口鼠标左键取点，回车结束。
    返回 (pts_ir, pts_vis)，各为 Nx2 float32。"""
    import cv2 as _cv

    class _Picker:
        def __init__(self, title, img):
            self.title, self.img = title, img
            self.pts = []

        def on_mouse(self, event, x, y, *_):
            if event == _cv.EVENT_LBUTTONDOWN:
                self.pts.append((float(x), float(y)))
                print(f"{self.title} 采点 # {len(self.pts)}: ({x},{y})")

    p_ir = _Picker("红外图(先点>=8个尖点,回车)", cv2.resize(ir_gray, (720, 720)))
    p_vis = _Picker("长焦图(对应点,回车)", cv2.resize(vis_bgr, (720, 720)))
    _cv.namedWindow(p_ir.title); _cv.setMouseCallback(p_ir.title, p_ir.on_mouse)
    _cv.namedWindow(p_vis.title); _cv.setMouseCallback(p_vis.title, p_vis.on_mouse)
    ir_show, vis_show = p_ir.img.copy(), p_vis.img.copy()
    for p, img in ((p_ir, ir_show), (p_vis, vis_show)):
        _cv.imshow(p.title, img)
    _cv.imshow(p_ir.title, ir_show); _cv.imshow(p_vis.title, vis_show)
    while True:
        k = _cv.waitKey(5) & 0xFF
        cur = cv2.convertScaleAbs(
            cv2.cvtColor(cv2.merge([ir_gray] * 3), cv2.COLOR_BGR2GRAY) if False else ir_show)
        _cv.imshow(p_ir.title, ir_show)
        _cv.imshow(p_vis.title, vis_show)
        if k in (13, 10):  # 回车结束该图取点
            break
        if k == 27:  # Esc 放弃
            sys.exit(0)
    _cv.destroyAllWindows()
    return np.asarray(p_ir.pts, np.float32), np.asarray(p_vis.pts, np.float32)


# ---------------- 步骤③ 云台零位与复核 ----------------
def gimbal_register(pan0: float, tilt0: float, latency_ms: float):
    _ensure_dir()
    np.savez(os.path.join(CALIB_DIR, "gimbal.npz"),
             pan0=pan0, tilt0=tilt0, latency_ms=latency_ms)
    print(f"云台基座记录：pan0={pan0}°, tilt0={tilt0}°, 指向延迟≈{latency_ms}ms")
    print("现场动作：云台扫过 3~5 个预置位后回拍靶标/尖点，用 H 投影复核 IR-RGB 残差是否仍 <=2px。")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("chess", help="棋盘标定可见光内参")
    c.add_argument("glob", help="棋盘图片通配，如 data/chess/*.jpg")
    c.add_argument("focal", choices=["wide", "telo"], help="广角/长焦")
    p = sub.add_parser("pair", help="共轭点单应拟合")
    p.add_argument("--ir", required=True, help="红外图路径")
    p.add_argument("--vis", required=True, help="长焦可见光图路径")
    p.add_argument("--near", action="store_true", help="近档(否则默认远档)")
    g = sub.add_parser("gimbal", help="云台零位与复核记录")
    g.add_argument("--pan0", type=float, required=True)
    g.add_argument("--tilt0", type=float, required=True)
    g.add_argument("--latency-ms", type=float, default=100)
    a = ap.parse_args()
    if a.cmd == "chess":
        calibrate_intrinsic(a.glob, a.focal)
    elif a.cmd == "pair":
        fit_homography(a.ir, a.vis, "near" if a.near else "far")
    elif a.cmd == "gimbal":
        gimbal_register(a.pan0, a.tilt0, a.latency_ms)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()