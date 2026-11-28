# -*- coding: utf-8 -*-
"""在受限目录下预生成困难子集的标签缓存，使评测脚本无需再写盘。

背景
----
``YOLOMultiModalImageDataset._load_ir_labels`` 会把扫描结果缓存到
``<labels 目录的父级>/<split>.cache_ir``（见 dataset.py L866）。
在沙箱/只读目录下写缓存会 PermissionError。

本脚本在**允许写入的时机**（数据集生成阶段）把缓存建好，
评测时命中缓存即直接读取，不再触发写入。
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(r"c:\Users\不如喝茶去\Desktop\双光谱毕设\MutilModel_3485988898")
sys.path.insert(0, str(REPO))


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\uav_hard_work")
    print(f"数据集根: {root}")
    if not root.is_dir():
        print("[错误] 目录不存在")
        return 1

    import yaml

    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLOMultiModalImageDataset

    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    hyp = get_cfg()
    for k, v in (("mosaic", 0.0), ("mixup", 0.0), ("cutmix", 0.0), ("copy_paste", 0.0),
                 ("mm_rgb_albu_enable", False), ("mm_x_non_geo_enable", False)):
        setattr(hyp, k, v)

    # 临时把 cfg 的 path 指向本目录（data.yaml 里可能还是 D 盘）
    cfg["path"] = str(root)

    ds = YOLOMultiModalImageDataset(
        img_path=str(root / "images" / "val"),
        data=cfg, x_modality="ir", imgsz=640,
        augment=False, hyp=hyp, rect=False, cache=False,
    )
    print(f"样本数: {len(ds)}")

    # 确认缓存文件已落盘
    for p in (root / "labels" / "val.cache", root / "labels_ir" / "val.cache_ir"):
        print(f"  {p.name}: exists={p.exists()}  size={p.stat().st_size if p.exists() else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
