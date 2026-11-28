"""修补旧数据增强对 bbox-only 双标签的翻转边界；仅在本轮入口安装。"""
from __future__ import annotations

import numpy as np


def install():
    from ultralytics.utils.instance import Instances

    def fliplr(self, width: int):
        if self._bboxes.format == "xyxy":
            x1 = self.bboxes[:, 0].copy()
            x2 = self.bboxes[:, 2].copy()
            self.bboxes[:, 0] = width - x2
            self.bboxes[:, 2] = width - x1
        else:
            self.bboxes[:, 0] = width - self.bboxes[:, 0]
        if self.segments is not None:
            self.segments[..., 0] = width - self.segments[..., 0]
        if self.keypoints is not None:
            self.keypoints[..., 0] = width - self.keypoints[..., 0]

    def flipud(self, height: int):
        if self._bboxes.format == "xyxy":
            y1 = self.bboxes[:, 1].copy()
            y2 = self.bboxes[:, 3].copy()
            self.bboxes[:, 1] = height - y2
            self.bboxes[:, 3] = height - y1
        else:
            self.bboxes[:, 1] = height - self.bboxes[:, 1]
        if self.segments is not None:
            self.segments[..., 1] = height - self.segments[..., 1]
        if self.keypoints is not None:
            self.keypoints[..., 1] = height - self.keypoints[..., 1]

    Instances.fliplr = fliplr
    Instances.flipud = flipud
    print("[seq-v1] bbox-only paired-label flip installed; polygon/keypoint paths preserved", flush=True)


def smoke():
    from ultralytics.data.multimodal_augment import MultiModalAsyncPerturb
    from ultralytics.data.augment import RandomFlip
    from ultralytics.utils.instance import Instances

    install()
    image = np.zeros((32, 48, 6), np.uint8)
    rgb = Instances(np.array([[3, 5, 13, 21]], dtype=np.float32), bbox_format="xyxy", normalized=False)
    ir = Instances(np.array([[6, 7, 18, 23]], dtype=np.float32), bbox_format="xyxy", normalized=False)
    labels = {"img": image, "instances": rgb, "instances_ir": ir,
              "cls": np.array([[0]], np.float32), "cls_ir": np.array([[0]], np.float32),
              "bbox_format": "xyxy", "normalized": False}
    result = RandomFlip(p=1, direction="horizontal")(labels)
    assert result["instances"].segments is None and result["instances_ir"].segments is None
    # RandomFlip intentionally leaves Instances in xywh form for the next affine transform.
    assert result["instances"]._bboxes.format == "xywh"
    assert np.array_equal(result["instances"].bboxes, [[40, 13, 10, 16]])
    assert np.array_equal(result["instances_ir"].bboxes, [[36, 15, 12, 16]])
    image[10:15, 12:17, 3:] = 255
    async_aug = MultiModalAsyncPerturb(p=1, translate_px=(2, 2), rotate_deg=(0, 0), target="x")
    moved = async_aug(result)
    assert moved["instances"].segments is None and moved["instances_ir"].segments is None
    return {"status": "passed", "checks": ["horizontal bbox-only flip RGB and IR", "IR-only warp retains bbox-only IR annotations"]}
