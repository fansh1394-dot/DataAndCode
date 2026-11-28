"""实验私有异步增强：RGB参考保持不变，IR图像与独立IR标签共同变换。"""
from __future__ import annotations

import random

import cv2
import numpy as np


def install():
    from ultralytics.data.multimodal_augment import MultiModalAsyncPerturb
    from ultralytics.utils.instance import Instances

    def transform(self, labels):
        labels["mm_ir_shift"] = 0.0
        if random.random() >= self.p:
            return labels
        image = labels["img"]
        h, w = image.shape[:2]
        if self.target != "x":
            raise ValueError("seq-v1 asynchronous augmentation fixes RGB as the reference")
        tx = random.randint(*self.translate_px) * random.choice((-1, 1))
        ty = random.randint(*self.translate_px) * random.choice((-1, 1))
        angle = random.uniform(*self.rotate_deg)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        matrix[:, 2] += (tx, ty)
        out = image.copy()
        out[:, :, self.primary_ch:] = cv2.warpAffine(image[:, :, self.primary_ch:], matrix, (w, h),
                                                   flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        instances = labels.get("instances_ir")
        if instances is None:
            raise ValueError("seq-v1 async requires independently transformable IR instances")
        if len(instances):
            instances.convert_bbox("xyxy")
            instances.denormalize(w, h)
            boxes = instances.bboxes
            corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 2)
            corners = cv2.transform(corners[None].astype(np.float32), matrix)[0].reshape(-1, 4, 2)
            moved = np.concatenate((corners.min(1), corners.max(1)), axis=1)
            moved[:, [0, 2]] = moved[:, [0, 2]].clip(0, w)
            moved[:, [1, 3]] = moved[:, [1, 3]].clip(0, h)
            keep = ((moved[:, 2:] - moved[:, :2]) > 0.01).all(1)
            labels["instances_ir"] = Instances(moved[keep], bbox_format="xyxy", normalized=False)
            labels["cls_ir"] = labels["cls_ir"][keep]
        labels["img"] = out
        labels["mm_ir_shift"] = float(np.hypot(tx, ty))
        return labels

    MultiModalAsyncPerturb.__call__ = transform
    print("[seq-v1] IR-only geometry: IR instances follow image warp; RGB image/GT unchanged; border=114", flush=True)
