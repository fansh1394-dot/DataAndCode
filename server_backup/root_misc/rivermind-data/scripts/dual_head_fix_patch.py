# ============================================================
# 双头验证期崩溃修复补丁（在 import ultralytics 之前执行一次）
# ============================================================
# 修什么
# ------
# 1) multimodal/train.py::get_validator 未对「双头+融合分支」分派，
#    验证期用 MultiModalDetectionValidator 校验 3 项损失，而双头实际产出
#    3*n_branches=9 项 -> RuntimeError: Validation loss dimension mismatch
# 2) dual_val.py 的 preprocess 走标准 /255（与训练精度契约不一致），
#    且 _swap_labels 未同步 batch_idx_ir（IR 分支评测会错帧）
# 3) dual_val.py 的 validator.speed 未填充、_load_model_for_eval 不认权重路径
#
# 用法：把本 cell 粘到「第 4 个 cell（准备代码）之后、训练 cell 之前」运行一次。
# 幂等：重复运行不会二次修改。

import ast
import os

REPO = CODE_DIR  # 由上游 cell 定义；本地复跑可用绝对路径覆盖

_PATCHES = [
    (
        'ultralytics/nn/mm/dual_val.py',
        'BRANCH_LOSS_NAMES',
        [
        (
            'from typing import Any, Dict, List, Optional, Tuple\n\nimport torch\n\nfrom ultralytics.models.yolo.detect.val import DetectionValidator\nfrom ultralytics.utils import LOGGER, TQDM\nfrom ultralytics.utils.metrics import DetMetrics\n\n__all__ = ["DualHeadDetectionValidator", "BRANCH_LABEL_KEYS"]\n',
            'from pathlib import Path\nfrom typing import Any, Dict, List, Optional, Tuple\n\nimport torch\n\nfrom ultralytics.data.multimodal.precision_contract import (\n    apply_dataset_precision_contract,\n    extract_batch_precision_contract,\n)\nfrom ultralytics.models.yolo.detect.val import DetectionValidator\nfrom ultralytics.utils import LOGGER, TQDM\nfrom ultralytics.utils.metrics import DetMetrics\nfrom ultralytics.utils.ops import Profile\nfrom ultralytics.utils.torch_utils import select_device\n\n__all__ = ["DualHeadDetectionValidator", "BRANCH_LABEL_KEYS", "BRANCH_LOSS_NAMES"]\n',
        ),
        (
            '    "fuse": ("bboxes", "cls"),\n}\n\n\nclass DualHeadDetectionValidator(DetectionValidator):',
            '    "fuse": ("bboxes", "cls"),\n}\n\n#: 各分支的检测损失列名，顺序须与 ``_BranchDetectionLoss`` 返回的 (box, cls, dfl) 一致。\n#: 训练侧 ``DualHeadDetectionLoss`` 按 branch_order 顺序拼接，故训练 CSV 的 loss 列\n#: 天然是 ``3 * n_branches`` 项；验证器若要标注这些列，必须用同一份命名。\nBRANCH_LOSS_NAMES: Dict[str, Tuple[str, str, str]] = {\n    "rgb": ("box_loss_rgb", "cls_loss_rgb", "dfl_loss_rgb"),\n    "ir": ("box_loss_ir", "cls_loss_ir", "dfl_loss_ir"),\n    "fuse": ("box_loss_fuse", "cls_loss_fuse", "dfl_loss_fuse"),\n}\n\n\nclass DualHeadDetectionValidator(DetectionValidator):',
        ),
        (
            '    # ------------------------------------------------------------------ #\n    # 关键：preprocess 需要同时搬运 IR 标签\n    # ------------------------------------------------------------------ #\n    def preprocess(self, batch: Dict[str, Any]) -> Dict[str, Any]:\n        """把 IR 标签也搬到设备上（原实现只搬 batch_idx/cls/bboxes）。"""\n        batch = super().preprocess(batch)\n        for k in ("bboxes_ir", "cls_ir"):\n            if k in batch and isinstance(batch[k], torch.Tensor):\n                batch[k] = batch[k].to(self.device)\n        return batch\n',
            '    # ------------------------------------------------------------------ #\n    # 关键：preprocess 必须与多模态训练共用同一套精度契约\n    # ------------------------------------------------------------------ #\n    def preprocess(self, batch: Dict[str, Any]) -> Dict[str, Any]:\n        """多模态感知的预处理，并与训练侧保持完全一致的归一化语义。\n\n        不能用 ``DetectionValidator.preprocess``（它对整张图做 ``/255``）：\n        多模态 batch 是 ``(B, 3+Xch, H, W)``，legacy+legacy 契约下 float 输入\n        只对 RGB 三通道 ``/255``、X 模态保持原值；整体 ``/255`` 会把 IR 通道\n        压到与训练时不同的值域，导致验证 mAP 与训练曲线不可比。\n\n        同时把 ``batch_idx_ir`` / ``bboxes_ir`` / ``cls_ir`` 一并搬到设备\n        （IR 分支评测需要按 IR 自己的帧索引取标签）。\n        """\n        batch["img"] = batch["img"].to(self.device, non_blocking=True)\n        raw_dtype = batch["img"].dtype\n        img = batch["img"].float()\n        img = apply_dataset_precision_contract(img, extract_batch_precision_contract(batch), raw_dtype=raw_dtype)\n        batch["img"] = img.half() if self.args.half else img\n\n        for k in ("batch_idx", "cls", "bboxes", "batch_idx_ir", "bboxes_ir", "cls_ir"):\n            if k in batch and isinstance(batch[k], torch.Tensor):\n                batch[k] = batch[k].to(self.device)\n\n        xch = self.data.get("Xch", 3) if getattr(self, "data", None) else 3\n        expected_channels = 3 + xch\n        if batch["img"].shape[1] != expected_channels:\n            LOGGER.warning(\n                f"期望{expected_channels}通道输入（RGB:3 + X:{xch}），但收到 {batch[\'img\'].shape[1]} 通道"\n            )\n        return batch\n',
        ),
        (
            '        swapped = dict(batch)\n        if box_key in batch:\n            swapped["bboxes"] = batch[box_key]\n        else:\n            swapped["bboxes"] = batch["bboxes"][:0]  # 空标签\n        if cls_key in batch:\n            swapped["cls"] = batch[cls_key]\n        else:\n            swapped["cls"] = batch["cls"][:0]\n        return swapped\n',
            '        swapped = dict(batch)\n        if box_key in batch:\n            swapped["bboxes"] = batch[box_key]\n            swapped["cls"] = batch.get(cls_key, batch["cls"][:0])\n            # 帧索引与框同源：IR 用 batch_idx_ir，其余沿用 batch_idx\n            bi_key = "batch_idx_ir" if box_key == "bboxes_ir" else "batch_idx"\n            if bi_key in batch:\n                swapped["batch_idx"] = batch[bi_key]\n        else:\n            swapped["bboxes"] = batch["bboxes"][:0]  # 空标签\n            swapped["cls"] = batch["cls"][:0]\n        return swapped\n',
        ),
        (
            '    # ------------------------------------------------------------------ #\n    # batch 标签临时替换：让父类的累加逻辑直接复用\n    # ------------------------------------------------------------------ #\n    @staticmethod\n    def _swap_labels(',
            '    def postprocess(self, preds: Any) -> List[Dict[str, torch.Tensor]]:\n        """NMS 后处理，兼容双头原始 dict 输出。\n\n        正常验证流程里每个分支的张量是分别喂进来的；但 AFSS 的\n        ``score_epoch`` 会直接把 ``model(batch["img"])`` 的**原始输出**交给\n        ``validator.postprocess(preds)``，双头下那是 ``{"rgb":..,"ir":..,"fuse":..}``\n        的 dict，直接送进 ``non_max_suppression`` 会 ``AttributeError: \'dict\' object\n        has no attribute \'shape\'``。\n\n        这里统一取主分支（融合头）张量再走父类 NMS：AFSS 打分只关心"这套样本\n        对融合主坐标系是否学够了"，单分支语义与该机制一致。\n        """\n        if isinstance(preds, dict):\n            preds = self._select_main_branch(preds)\n        return super().postprocess(preds)\n\n    # ------------------------------------------------------------------ #\n    # batch 标签临时替换：让父类的累加逻辑直接复用\n    # ------------------------------------------------------------------ #\n    @staticmethod\n    def _swap_labels(',
        ),
        (
            '    def print_results(self) -> None:\n        """打印主指标 + 各分支指标。"""\n        super().print_results()\n        for name, m in self.branch_metrics.items():\n            try:\n                self.logger.info(f"--- 分支 [{name}] ---")\n                self.logger.info(str(m))\n            except Exception:  # pragma: no cover\n                pass\n',
            '    def print_results(self) -> None:\n        """打印主指标 + 各分支指标。"""\n        super().print_results()\n        for name, m in self.branch_metrics.items():\n            try:\n                self.logger.info(f"--- 分支 [{name}] ---")\n                self.logger.info(str(m))\n            except Exception:  # pragma: no cover\n                pass\n\n    # ------------------------------------------------------------------ #\n    # 前向输出归一化：双头输出是 dict，父类若干入口按张量处理\n    # ------------------------------------------------------------------ #\n    def _select_main_branch(self, preds_raw: Any) -> Any:\n        """从双头输出中取主分支（融合头）张量，供父类风格的入口复用。\n\n        融合主坐标系为 RGB，且论文主指标取自融合头，故 AFSS 打分等\n        复用父类流程的入口统一以 ``fuse`` 为准。\n        """\n        if isinstance(preds_raw, dict):\n            key = "fuse" if "fuse" in preds_raw else next(iter(preds_raw))\n            return self._unwrap_branch_preds(preds_raw[key])\n        return preds_raw\n\n    # ------------------------------------------------------------------ #\n    # AFSS 按样本打分：与 detect 适配器契约对齐（供 AFSS 启用时复用）\n    # ------------------------------------------------------------------ #\n    def afss_score_sample(self, pred: Any, batch: Dict[str, Any], si: int) -> Dict[str, Any]:\n        """构造单样本 AFSS 打分行。\n\n        ``pred`` 由调用方保证已是**单样本的后处理结果**（``{"bboxes","conf","cls"}``）：\n        ``afss_score_batch`` 负责把双头 dict 归一化并按 batch 维拆开。\n        """\n        from ultralytics.engine.afss.tasks.detect import build_detect_afss_score_row\n\n        if "im_file" not in batch:\n            raise KeyError("AFSS sample scoring requires batch[\'im_file\']")\n\n        pbatch = self._prepare_batch(si, batch)\n        predn = self._prepare_pred(pred, pbatch)\n        result = self._process_batch(predn, pbatch)\n        tp = result["tp"]\n        matched = int(tp[:, 0].sum()) if len(tp) else 0\n        return build_detect_afss_score_row(\n            im_file=str(batch["im_file"][si]),\n            matched=matched,\n            pred_count=int(len(predn["cls"])),\n            gt_count=int(len(pbatch["cls"])),\n            task_name="detect",\n        )\n\n    def afss_score_batch(self, preds: Any, batch: Dict[str, Any]) -> List[Dict[str, Any]]:\n        """对整批打分。\n\n        AFSS 的 ``score_epoch`` 传入的是**未后处理**的双头 dict，\n        此时先取主分支（融合头）做一次 NMS，得到 ``List[dict]``（长度 = batch），\n        再逐样本打分。若传入的已是后处理结果则直接逐样本使用。\n        """\n        if isinstance(preds, dict):\n            preds = self._select_main_branch(preds)\n        # 每个元素已是 {"bboxes","conf","cls"} 的后处理 dict 时不再重复 NMS\n        if isinstance(preds, (list, tuple)) and preds and isinstance(preds[0], dict) and "conf" in preds[0]:\n            per_sample = list(preds)\n        else:\n            per_sample = self.postprocess(preds)\n        return [self.afss_score_sample(pred, batch, si) for si, pred in enumerate(per_sample)]\n\n    def score_sample(self, pred: Any, batch: Dict[str, Any], si: int) -> Dict[str, Any]:\n        """Backward-compatible AFSS sample helper for legacy scorer calls."""\n        return self.afss_score_sample(pred, batch, si)\n\n    def score_batch(self, preds: Any, batch: Dict[str, Any]) -> List[Dict[str, Any]]:\n        """Backward-compatible AFSS batch helper for legacy scorer calls."""\n        return self.afss_score_batch(preds, batch)\n',
        ),
        ],
    ),
    (
        'ultralytics/models/yolo/multimodal/train.py',
        '_is_dual_head_architecture',
        [
        (
            '    def get_validator(self):\n        """\n        获取多模态检测验证器。\n\n        Returns:\n            MultiModalDetectionValidator: 多模态验证器实例\n        """\n        # Validator always uses standard detection loss_names (no distill columns).\n        # Distillation loss columns are only for training progress bar, set in\n        # _setup_train after runtime init.\n        self.loss_names = ("box_loss", "cls_loss", "dfl_loss")\n\n        # 延迟导入避免循环依赖\n        from ultralytics.models.yolo.multimodal.val import MultiModalDetectionValidator\n\n        return MultiModalDetectionValidator(\n            self.test_loader,\n            save_dir=self.save_dir,\n            args=copy(self.args),\n            _callbacks=self.callbacks\n        )\n',
            '    def _is_dual_head_architecture(self) -> bool:\n        """当前模型是否为「双头 + 融合分支」架构（末层为 DualHeadFusionDetect）。"""\n        try:\n            from ultralytics.nn.mm.dual_head import DualHeadFusionDetect\n        except Exception:  # pragma: no cover - 依赖缺失\n            return False\n        try:\n            inner = getattr(self, "model", None)\n            inner = getattr(inner, "model", inner)  # 解包 YOLOMM/Model 外壳\n            return isinstance(inner[-1], DualHeadFusionDetect)\n        except Exception:\n            return False\n\n    def _dual_head_loss_names(self) -> tuple:\n        """双头架构下 ``loss_items`` 的列名（rgb/ir/fuse 各 box/cls/dfl，共 9 项）。\n\n        顺序须与 ``DualHeadDetectionLoss.forward`` 的拼接顺序（``branch_order``）一致。\n        """\n        from ultralytics.nn.mm.dual_val import BRANCH_LOSS_NAMES\n\n        names = []\n        for branch in ("rgb", "ir", "fuse"):\n            names.extend(BRANCH_LOSS_NAMES[branch])\n        return tuple(names)\n\n    def get_validator(self):\n        """\n        获取多模态检测验证器。\n\n        双头 + 融合分支架构下必须改用 ``DualHeadDetectionValidator``：该架构一次前向\n        输出三组预测（RGB / IR / 融合），需要用**各自模态的标签**分别算 mAP，标准\n        ``MultiModalDetectionValidator`` 只按 ``batch["bboxes"]`` 评一套，且其验证损失\n        校验假定 3 项（单头），会与双头实际的 9 项冲突并在验证期抛错。\n\n        Returns:\n            DetectionValidator: 分模态验证器（双头）或多模态验证器（其余架构）。\n        """\n        # Validator always uses standard detection loss_names (no distill columns).\n        # Distillation loss columns are only for training progress bar, set in\n        # _setup_train after runtime init.\n        if self._is_dual_head_architecture():\n            # 双头：loss_items 为 3*n_branches 项，训练侧表头/CSV 也须同步展开，\n            # 否则 label_loss_items 会把 9 项 zip 到 3 个键上而丢掉 6 项。\n            self.loss_names = self._dual_head_loss_names()\n            from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator\n\n            LOGGER.info(f"双头 + 融合分支：启用分模态评测器，loss_names={list(self.loss_names)}")\n            return DualHeadDetectionValidator(\n                self.test_loader,\n                save_dir=self.save_dir,\n                args=copy(self.args),\n                _callbacks=self.callbacks,\n            )\n\n        self.loss_names = ("box_loss", "cls_loss", "dfl_loss")\n\n        # 延迟导入避免循环依赖\n        from ultralytics.models.yolo.multimodal.val import MultiModalDetectionValidator\n\n        return MultiModalDetectionValidator(\n            self.test_loader,\n            save_dir=self.save_dir,\n            args=copy(self.args),\n            _callbacks=self.callbacks\n        )\n',
        ),
        ],
    ),
]


def _apply(repo, patches):
    """对仓库源码应用补丁，返回 (改动文件数, 已完成标记数, 是否全部已打过)。"""
    changed, skipped, details = 0, 0, []
    for rel, marker, pairs in patches:
        path = os.path.join(repo, rel)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if marker in text:
            skipped += 1
            details.append(f"  已打过，跳过: {rel}")
            continue
        for old, new in pairs:
            n = text.count(old)
            if n != 1:
                raise RuntimeError(f"锚点命中 {n} 次（应为 1），源码版本不匹配: {rel}\n{old[:160]}")
            text = text.replace(old, new, 1)
        ast.parse(text)  # 语法自检，防止补丁后文件损坏
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        changed += 1
        details.append(f"  已修复: {rel}")
    return changed, skipped, details


_changed, _skipped, _details = _apply(REPO, _PATCHES)
print("=" * 60)
print("双头修复补丁：" + (f"应用 {_changed} 个文件" if _changed else "无需改动（已打过）"))
for d in _details:
    print(d)
print("=" * 60)

# 清掉可能被 import 过的旧模块，确保后续 import 到打过补丁的源码
import sys
for _m in [m for m in list(sys.modules) if m == "ultralytics" or m.startswith("ultralytics.")]:
    del sys.modules[_m]
print("已清理 ultralytics 模块缓存，后续 import 将加载补丁后的源码。")
