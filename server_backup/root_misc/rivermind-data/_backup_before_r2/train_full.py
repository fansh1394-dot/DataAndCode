# -*- coding: utf-8 -*-
"""完整训练配置（服务器用）。

与 trainMM.py（冒烟测试版，epochs=2）的区别：
    - epochs / close_mosaic 等改为完整训练值
    - 增加路线 A / B / C 的权重初始化开关
    - 增加训练前自检调用（可选）
    - 训练结束后自动提示跑配准验收

用法：
    # 路线 A：随机初始化（默认）
    python train_full.py --route A

    # 路线 B：用单模态 COCO 权重初始化骨干
    python train_full.py --route B --pretrained /root/autodl-tmp/yolo11n.pt

    # 路线 C：用已有本项目多模态权重续训/微调
    python train_full.py --route C --pretrained /root/code/.../best.pt

    # 先做训练前自检，再训练
    python train_full.py --route A --preflight

    # 覆盖批次/轮数（按显存调整）
    python train_full.py --route A --epochs 200 --batch 32

    # ---- 双头 + 融合分支（2026-09-22 新增，对应消融 A0 / B6）----
    # A0-2：双头 + DFSC（推荐）
    python train_full.py --route A --config dual-fusion --label-from dual \
        --mm-dfs-weight 0.5 --name abl_A0-2_dual_head_dfs

    # A0-3：双头但关闭 DFSC
    python train_full.py --route A --config dual-fusion --label-from dual \
        --mm-dfs-weight 0.0 --name abl_A0-3_dual_head_nodfs

    # ---- 红外单模态（消融 A2 / 泛化 G2-G4）----
    # 必须 --label-from ir，否则会继承 RGB-IR 之间 3.62pp 的系统性偏移
    python train_full.py --route A --config baseline --single-modal x \
        --label-from ir --name single_ir

    # 仅预览标签映射改写，不实际写盘
    python train_full.py --route A --config dual-fusion \
        --label-from dual --label-from-dry-run

注意：本脚本不改动 trainMM.py，两者可并存。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# 默认配置（按需修改这里，或用命令行覆盖）
# --------------------------------------------------------------------------- #

# 预置的消融配置别名 -> 模型 YAML 相对路径。
# 这些配置共享同一套"双路骨干 + P4/P5 中期融合"骨架，
# 差异仅在融合层之后插入的模块，构成标准消融对照。
CONFIG_ALIASES = {
    # 纯基线：融合后用 C2PSA，无任何特色模块 —— 论文的对照基准
    "baseline": "ultralytics/cfg/models/mm/yolo11n-mm-mid.yaml",
    # 改进版 A：融合后插入 Poly_Kernel_Inception_Block
    "pki": "ultralytics/cfg/models/mm/yolo11n-mm-mid-pki.yaml",
    # 改进版 B：融合后插入 C3k2_PKIModule（当前项目默认）
    "c3k2-pki": "ultralytics/cfg/models/mm/detect/yolo11/extraction/yolo11n-mm-c3k2_pkimodule.yaml",
    # 小目标专项：含 P2 高分辨率检测头
    "mid-p2": "ultralytics/cfg/models/mm/yolo11n-mm-mid-p2.yaml",
    # 融合策略对照
    "early": "ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-early.yaml",
    "asymmetric": "ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-asymmetric.yaml",
    "late-ref": "ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-late-ref.yaml",
    # 双头 + 融合分支（2026-09-22 新增）：三个独立检测头，
    # rgb 头 ← RGB 标签；ir 头 ← IR 标签(labels_ir)；fuse 头 ← RGB 标签。
    # 需配合双标签数据集（prepare_mm_dataset.py --label-from dual）使用。
    "dual-fusion": "ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-dual-fusion.yaml",
    # B1：融合头双坐标系监督。在 dual-fusion 基础上，为融合分支增设第二个检测头
    # fuse_ir（复用融合 neck 特征 47/49/51，← IR 坐标系标签 labels_ir/），
    # 使融合特征必须同时能解码出 RGB 系与 IR 系两组框。
    # 与 dual-fusion 的差异仅两行（多一个 Detect、聚合层 4 输入），属同一骨架的
    # 监督策略变体，可直接与 dual-fusion 对照。
    "dual-fusion-b1": "ultralytics/cfg/models/mm/detect/yolo11/base/yolo11n-mm-dual-fusion-b1.yaml",
}

#: 使用「双头 + 融合分支」聚合层的配置别名集合（含 B1 变体）。
DUAL_HEAD_CONFIGS = ("dual-fusion", "dual-fusion-b1")

DEFAULTS = {
    # 模型结构（默认基线：yolo11n-mm-mid，融合后为 C2PSA，无特色模块）
    "model_yaml": CONFIG_ALIASES["baseline"],
    "scale": "n",

    # 数据（服务器路径）
    "data": "/root/autodl-tmp/uav_data/data.yaml",

    # 完整训练超参（RTX 4090 24G 调优，详见下方说明）
    "epochs": 150,          # 冒烟测试是 2；单类别 2.8 万训练对，150 足够收敛
    "batch": 32,            # 4090 24G：batch 32 实测占用约 14-17G；显存紧可降到 16
    "imgsz": 640,           # 【不要降低】目标偏小(中位 37px)，降到 512 会损失精度
    "workers": 16,          # 4090 机器 CPU 通常充足；不够降到 8
    # 缓存模式：none（默认）
    #   ram  : 解码后图像全放内存。实测需 train 26GB + val 10.6GB ≈ 37GB，
    #          本项目规模必然 OOM，禁用。
    #   disk : 缓存落盘，内存占用可忽略，但需约 37GB 磁盘空间。
    #          仅当数据盘剩余 > 60GB 时才建议使用。
    #   none : 不缓存，靠 workers 并行读取。在 NVMe 高速盘上（实测 1.6GB/s）
    #          速度损失有限（约 5-15%），且不占内存与磁盘，最稳妥。
    "cache": "none",
    "close_mosaic": 15,     # 最后 15 轮关闭 mosaic，利于收敛（冒烟测试是 0）
    "patience": 50,         # 早停耐心值
    "save_period": 10,      # 每 10 轮存一次检查点
    "amp": True,            # 混合精度；若 loss 出现 nan 改为 False

    # 输出
    "project": "ResTest",
    "name": "yolomm-c3k2-pkimodule-full",
}

ROUTE_HELP = {
    "A": "随机初始化（不加载预训练权重）",
    "B": "单模态 COCO 权重初始化骨干（需 --pretrained 指向单模态 .pt）",
    "C": "已有本项目多模态权重续训 / 微调（需 --pretrained 指向多模态 .pt）",
}


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    ap = argparse.ArgumentParser(
        description="完整训练配置（服务器用）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="路线说明：\n" + "\n".join(f"  {k}: {v}" for k, v in ROUTE_HELP.items()))
    ap.add_argument("--route", choices=["A", "B", "C"], default="A",
                    help="权重初始化路线，默认 A")
    ap.add_argument("--pretrained", default=None,
                    help="预训练权重路径（路线 B / C 必填）")
    ap.add_argument("--config", default=None,
                    help="模型配置别名或 YAML 路径。可用别名：" +
                         " | ".join(CONFIG_ALIASES.keys()) +
                         "（默认 baseline）")
    ap.add_argument("--data", default=None, help="data.yaml 路径")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--cache", default=None,
                    help="缓存模式：none | disk | ram（默认 none。ram 需约 37G 内存会 OOM；"
                         "disk 需约 37G 磁盘空间，仅在剩余 >60G 时用）")
    ap.add_argument("--device", default="0", help="GPU 编号，如 0 或 0,1")
    ap.add_argument("--single-modal", default=None,
                    choices=["rgb", "thermal", "depth", "x", "fuse"],
                    help="单模态消融：构建期注入单模态结构。"
                         "可选 rgb | thermal | depth | x | fuse（x 即红外）。"
                         "不设则为双模态融合。")
    ap.add_argument("--modality", default=None,
                    help="模态消融（运行时）：如 rgb。注意与 --single-modal 不同。")
    ap.add_argument("--name", default=None, help="输出目录名")
    ap.add_argument("--resume", action="store_true", help="从上次中断处续训")
    ap.add_argument("--preflight", action="store_true",
                    help="训练前先跑 tools/preflight_train.py 自检")
    ap.add_argument("--force", action="store_true",
                    help="自检不通过时仍然继续训练")

    # ------------------------------------------------------------------ #
    # 双标签数据集（2026-09-22 新增）
    # ------------------------------------------------------------------ #
    grp_label = ap.add_argument_group(
        "双标签数据集",
        "控制 labels/labels_ir 两套标签的来源。单模态红外训练（A2/G2-G4）"
        "必须用 IR 标签，否则会继承 RGB-IR 之间的系统性偏移。")
    grp_label.add_argument("--label-from", default=None,
                           choices=["vis", "ir", "dual", "keep"],
                           help="标签来源：vis=仅可见光标签(默认行为，沿用 data.yaml)；"
                                "ir=主标签目录指向 labels_ir（红外单模态必用）；"
                                "dual=双标签模式(labels/ + labels_ir/)；"
                                "keep=不修改 data.yaml（默认）。"
                                "会按需改写 data.yaml 的 labels 映射。")
    grp_label.add_argument("--label-from-dry-run", action="store_true",
                           help="只打印将要写入的 labels 映射，不实际改写 data.yaml")

    # ------------------------------------------------------------------ #
    # 双头 + 融合分支（2026-09-22 新增，仅 --config dual-fusion 时生效）
    # ------------------------------------------------------------------ #
    grp_dual = ap.add_argument_group(
        "双头 + 融合分支",
        "仅在 --config dual-fusion / dual-fusion-b1 下生效。检测头各自监督："
        "rgb 头 ← RGB 标签；ir 头 ← IR 标签；fuse 头 ← RGB 标签；"
        "fuse_ir 头 ← IR 标签（仅 B1 变体存在）。")
    grp_dual.add_argument("--mm-dual-w-rgb", type=float, default=None,
                          help="RGB 头检测损失权重（默认 1.0）")
    grp_dual.add_argument("--mm-dual-w-ir", type=float, default=None,
                          help="IR 头检测损失权重（默认 1.0）。"
                               "若 IR 标签质量较差可适当降低")
    grp_dual.add_argument("--mm-dual-w-fuse", type=float, default=None,
                          help="融合头检测损失权重（默认 1.0）。"
                               "论文主指标来自此头，通常不建议降低")
    # ---- B1（融合头双坐标系监督）新增 ----
    grp_dual.add_argument("--mm-dual-w-fuse-ir", type=float, default=None,
                          help="B1：融合分支 IR 坐标系头（fuse_ir）损失权重（默认 1.0）。"
                               "仅在 --config dual-fusion-b1 下存在该头，其它配置下该参数"
                               "即使传入也不产生任何计算。若 IR 标签质量较差可适当降低")
    grp_dual.add_argument("--mm-dual-w-fuse-ir-consist", type=float, default=None,
                          help="B1：fuse 与 fuse_ir 两头的分类响应一致性权重"
                               "（默认 0.0=关闭）。作用于同一组融合特征的两个坐标系"
                               "输出，用于抑制同一特征给出矛盾语义")
    grp_dual.add_argument("--mm-dfs-weight", type=float, default=None,
                          help="DFSC 目标级跨模态语义一致性损失总权重"
                               "（默认 0.0=关闭，推荐 0.5）")
    grp_dual.add_argument("--mm-dfs-mode", default=None, choices=["cls", "feat"],
                          help="DFSC 采样位置：cls=分类分支(cv3)输出（默认，语义更集中）；"
                               "feat=neck 特征图（更底层，开销更大）")
    grp_dual.add_argument("--mm-dfs-temperature", type=float, default=None,
                          help="DFSC 余弦相似度温度（默认 1.0，越大约束越严格）")
    grp_dual.add_argument("--mm-dual-consist-weight", type=float, default=None,
                          help="跨头分类响应一致性权重（默认 0.0=关闭）")
    # ---- 模态 dropout（B1-2 用：让模型见过「单模态失效」样本）----
    grp_dual.add_argument("--mm-modal-dropout", type=float, default=None, dest="mm_modal_dropout_p",
                          help="模态随机遮挡概率（默认 0.0=关闭，推荐 0.3）。"
                               "训练时随机把某一模态的局部区域置零，制造「单模态局部失效」样本。"
                               "困难子集全部是单模态失效帧，而默认训练集不含此类样本 —— "
                               "不开这项，模型在 A 组上没有任何泛化依据。")
    # ---- 路线二：融合颈 RGB 半边随机屏蔽（打破「伪融合」退化）----
    # 诊断结论：在融合颈 Concat 处把 RGB 半边置零后，fuse 头损失直接归零
    # （0.05 -> 0.00），rgb/ir 头完全不变 —— 融合头实际只读 RGB 半边，
    # IR 半边被优化成近零通路，所谓「融合增益」并不来自红外。
    # 本组参数在训练时按概率切断融合分支的 RGB 支路，强迫 IR 通路吃到梯度。
    grp_dual.add_argument("--mm-fusion-rgb-mask", type=float, default=None,
                          dest="mm_fusion_rgb_mask_p", metavar="P",
                          help="融合颈 RGB 半边屏蔽概率（默认 0.0=关闭，推荐 0.3）。"
                               "仅训练生效；eval/验证/推理恒不激活，既有 best.pt 推理行为不变。"
                               "与 --mm-modal-dropout 的区别：后者会让整个 RGB backbone 塌陷、"
                               "rgb 头一起坏掉，本项只切断融合分支的一条支路，rgb 头通路保持完整作为对照。")
    grp_dual.add_argument("--mm-fusion-rgb-mask-epoch-start", type=int, default=None,
                          dest="mm_fusion_rgb_mask_epoch_start", metavar="N",
                          help="从第 N 个 epoch 起才启用屏蔽（默认 0=立即启用）。"
                               "设定 N>0 时前 N 个 epoch 保持原始数据分布，让模型先收敛出基线表示，"
                               "再施加通路约束，避免早期梯度冲突。")
    grp_dual.add_argument("--mm-fusion-rgb-mask-fill", default=None,
                          choices=["zero", "channel_mean"],
                          dest="mm_fusion_rgb_mask_fill",
                          help="RGB 半边的填充方式（默认 zero）。"
                               "zero=置零，与诊断脚本同口径，实验结论可直接对比；"
                               "channel_mean=替换为通道空间均值，可避免置零改变后续 C3k2 中 "
                               "BatchNorm 的输入均值偏置。")
    return ap.parse_args()


def run_preflight(data: str) -> bool:
    """调用训练前自检脚本。

    Args:
        data: data.yaml 路径。

    Returns:
        True 表示自检通过。
    """
    import subprocess
    script = PROJ / "tools" / "preflight_train.py"
    if not script.exists():
        print("[警告] 未找到 tools/preflight_train.py，跳过自检")
        return True

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    r = subprocess.run([sys.executable, str(script), "--data", data],
                       cwd=str(PROJ), env=env)
    return r.returncode == 0


def check_route(route: str, pretrained: str | None) -> None:
    """校验路线与权重参数是否匹配。

    Args:
        route: 路线字母。
        pretrained: 权重路径。

    Raises:
        SystemExit: 参数不合法时退出。
    """
    if route in ("B", "C") and not pretrained:
        print(f"[错误] 路线 {route} 必须提供 --pretrained 权重路径。")
        print(f"       路线说明：{ROUTE_HELP[route]}")
        raise SystemExit(2)
    if pretrained and not Path(pretrained).exists():
        print(f"[错误] 权重文件不存在: {pretrained}")
        raise SystemExit(2)
    if route == "B":
        print("[提示] 路线 B 的前提是单模态权重与多模态模型参数名能对上。")
        print("       若 load 时 Transferred 占比很低，建议改用路线 A。")
        print("       可用 python tools/preflight_train.py --test-weight <路径> 实测。")


# --------------------------------------------------------------------------- #
# 标签来源控制（2026-09-22 新增）
# --------------------------------------------------------------------------- #

#: 各标签模式要写入 data.yaml 的 labels 映射
LABEL_MODE_MAP = {
    # 仅可见光：主标签目录 = labels/，次标签同为 labels/（不启用双标签）
    "vis": {"rgb": "labels", "ir": "labels"},
    # 仅红外：主标签目录 = labels_ir/（红外单模态必用，绕开 RGB-IR 系统性偏移）
    "ir": {"rgb": "labels_ir", "ir": "labels_ir"},
    # 双标签：rgb 头用 visible.json 标签，ir 头用 infrared.json 标签
    "dual": {"rgb": "labels", "ir": "labels_ir"},
}


def _dump_yaml_fallback(data: dict, path: Path) -> None:
    """无 PyYAML 时的极简 YAML 写出（仅覆盖本脚本用到的顶层结构）。"""
    lines = []
    for k, v in data.items():
        if isinstance(v, dict):
            lines.append(f"{k}:")
            for kk, vv in v.items():
                lines.append(f"  {kk}: {vv}")
        elif isinstance(v, (list, tuple)):
            lines.append(f"{k}:")
            for item in v:
                lines.append(f"  - {item}")
        else:
            lines.append(f"{k}: {v}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_label_from(data_path: str, mode: str | None, dry_run: bool = False) -> bool:
    """按 ``--label-from`` 改写 data.yaml 的 ``labels`` 映射。

    为什么需要这一步
    ----------------
    数据层通过 data.yaml 的 ``labels`` 映射决定从哪个目录读标签：

    - ``labels: {rgb: labels, ir: labels_ir}`` -> 启用双标签（dual_labels_configured=True）
    - 无 ``labels`` 映射 -> 退回单标签，**IR 头将得不到监督**（静默降级，不报错）

    红外单模态实验（消融 A2、泛化 G2–G4）必须把主标签目录指向 ``labels_ir``，
    否则会继承 RGB 与 IR 之间 3.62 pp 的系统性偏移，使对照失去意义。

    Args:
        data_path: data.yaml 路径。
        mode: ``vis`` / ``ir`` / ``dual``；None 或 ``keep`` 表示不改写。
        dry_run: True 时只打印，不写盘。

    Returns:
        True 表示成功（含"未做修改"的情况）。
    """
    if not mode or mode == "keep":
        return True

    mapping = LABEL_MODE_MAP.get(mode)
    if mapping is None:
        print(f"[错误] 未知的 --label-from 取值: {mode}")
        return False

    p = Path(data_path)
    if not p.exists():
        print(f"[错误] data.yaml 不存在，无法改写标签映射: {p}")
        return False

    try:
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except ImportError:
        yaml = None
        # 无 PyYAML：用极简解析（本脚本只关心顶层键）
        data = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or ":" not in s:
                continue
            k, _, v = s.partition(":")
            if line.startswith((" ", "\t")):
                continue
            data[k.strip()] = v.strip().split(" #")[0].strip()
    except Exception as e:
        print(f"[错误] 解析 data.yaml 失败: {type(e).__name__}: {e}")
        return False

    old = data.get("labels")
    data["labels"] = dict(mapping)

    print(f"\n[标签来源] --label-from {mode}")
    print(f"           data.yaml : {p}")
    print(f"           labels 映射: {old}  ->  {data['labels']}")

    if dry_run:
        print("           (dry-run，未写盘)")
        return True

    # 备份一次原文件，便于回滚
    bak = p.with_suffix(".yaml.bak_label")
    if not bak.exists():
        bak.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"           已备份原文件 -> {bak.name}")

    try:
        if yaml is not None:
            p.write_text(
                yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
        else:
            _dump_yaml_fallback(data, p)
    except Exception as e:
        print(f"[错误] 写入 data.yaml 失败: {type(e).__name__}: {e}")
        return False

    # 与数据层保持一致的提示
    if mode == "dual":
        print("           提示：训练日志应出现 "
              "'IR labels: N images' 且 dual_labels_configured=True")
    elif mode == "ir":
        print("           提示：主标签目录已指向 labels_ir，"
              "适用于红外单模态（A2 / G2-G4）")
    return True


def main() -> int:
    """训练主流程。"""
    args = parse_args()
    cfg = dict(DEFAULTS)
    for k in ("data", "epochs", "batch", "imgsz", "workers", "name", "cache"):
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v

    # cache 归一化：none/False -> False；ram/disk -> 对应字符串
    cache_mode = cfg["cache"]
    if isinstance(cache_mode, str):
        cm = cache_mode.strip().lower()
        cfg["cache"] = False if cm in ("none", "false", "0", "") else cm

    # --config 解析：别名或直接给 YAML 路径
    config_label = "baseline"
    if args.config:
        key = args.config.strip()
        if key in CONFIG_ALIASES:
            cfg["model_yaml"] = CONFIG_ALIASES[key]
            config_label = key
        else:
            cfg["model_yaml"] = key
            config_label = Path(key).stem

    # ---- 双头 + 融合分支的参数校验（必须先于自动命名，因为它会补 args.label_from）----
    is_dual_head = config_label in DUAL_HEAD_CONFIGS
    #: B1 变体：融合分支额外挂载 IR 坐标系检测头（fuse_ir）
    is_b1 = config_label == "dual-fusion-b1"
    dual_args_used = any([
        args.mm_dual_w_rgb is not None, args.mm_dual_w_ir is not None,
        args.mm_dual_w_fuse is not None, args.mm_dfs_weight is not None,
        args.mm_dfs_mode is not None, args.mm_dfs_temperature is not None,
        args.mm_dual_consist_weight is not None,
        args.mm_dual_w_fuse_ir is not None,
        args.mm_dual_w_fuse_ir_consist is not None,
        args.mm_fusion_rgb_mask_p is not None,
        args.mm_fusion_rgb_mask_epoch_start is not None,
        args.mm_fusion_rgb_mask_fill is not None,
    ])
    if dual_args_used and not is_dual_head:
        print(f"[错误] 指定了 --mm-dual-* / --mm-dfs-* 参数，"
              f"但 --config 不是 dual-fusion / dual-fusion-b1（当前：{config_label}）。")
        print("       这些参数仅对双头 + 融合分支架构有效。")
        return 2

    # B1 专属参数落到非 B1 配置上：结构里根本没有 fuse_ir 头，给了也不会生效，
    # 属于典型的"以为调了其实没调"，必须显式拦截而不是静默忽略。
    if (args.mm_dual_w_fuse_ir is not None or args.mm_dual_w_fuse_ir_consist is not None) and not is_b1:
        print(f"[错误] 指定了 B1 专属参数（--mm-dual-w-fuse-ir / "
              f"--mm-dual-w-fuse-ir-consist），但 --config 不是 dual-fusion-b1"
              f"（当前：{config_label}）。")
        print("       这些参数仅在融合分支挂载 fuse_ir 头（-b1 配置）时才有意义。")
        return 2

    if is_dual_head:
        # 双头架构必须配双标签数据集，否则 IR 头无监督（数据层会静默降级）
        if args.label_from is None:
            print("[提示] 检测到 dual-fusion 架构，建议显式指定 --label-from dual，")
            print("       以确保 data.yaml 含双标签映射（labels/ + labels_ir/）。")
            print("       将自动按 dual 处理。")
            args.label_from = "dual"
        elif args.label_from in ("vis", "ir"):
            print(f"[警告] dual-fusion 搭配 --label-from {args.label_from}：")
            print("       此时两套标签同源，IR 头与 RGB 头学到的是同一坐标系，")
            print("       双头架构的核心价值（红外侧独立监督）将丧失。")
            print("       如确为消融对照可忽略，否则请改用 --label-from dual。")

    # ---- 未显式指定 name 时自动命名（放在参数校验之后，确保后缀反映最终设置）----
    if args.name is None:
        if args.config:
            cfg["name"] = f"yolomm-{config_label}"
        # 单模态消融时追加后缀，避免与双模态结果混淆
        if args.single_modal:
            cfg["name"] = f"{cfg['name']}-{args.single_modal}"
        # 标签来源与 DFSC 状态也进名字，避免不同设置互相覆盖
        if args.label_from and args.label_from != "keep":
            cfg["name"] = f"{cfg['name']}-lbl{args.label_from}"
        if args.mm_dfs_weight is not None:
            cfg["name"] = f"{cfg['name']}-dfs{args.mm_dfs_weight}"
        # B1 双坐标系监督状态进名字：fuse_ir 头权重非默认时标注，避免与
        # dual-fusion 及其它 B1 权重设置互相覆盖。
        if is_b1 and args.mm_dual_w_fuse_ir is not None:
            cfg["name"] = f"{cfg['name']}-fir{args.mm_dual_w_fuse_ir}"
        # 路线二状态进名字：屏蔽概率与启动 epoch 都标注，避免与基线/其它 p 互相覆盖
        if args.mm_fusion_rgb_mask_p is not None:
            cfg["name"] = f"{cfg['name']}-frm{args.mm_fusion_rgb_mask_p:g}"
            if args.mm_fusion_rgb_mask_epoch_start:
                cfg["name"] = f"{cfg['name']}-e{args.mm_fusion_rgb_mask_epoch_start}"
            if args.mm_fusion_rgb_mask_fill and args.mm_fusion_rgb_mask_fill != "zero":
                cfg["name"] = f"{cfg['name']}-{args.mm_fusion_rgb_mask_fill}"

    print("=" * 72)
    print(f"完整训练 ｜ 路线 {args.route}：{ROUTE_HELP[args.route]}")
    print("=" * 72)
    for k in ("model_yaml", "data", "epochs", "batch", "imgsz", "close_mosaic",
              "workers", "cache", "amp", "name"):
        print(f"  {k:<14} = {cfg[k]}")
    print(f"  {'pretrained':<14} = {args.pretrained or '(无，随机初始化)'}")
    print(f"  {'device':<14} = {args.device}")
    print(f"  {'architecture':<14} = "
          f"{('双头+融合分支' + ('（B1 双坐标系监督）' if is_b1 else '')) if is_dual_head else '单头融合'}")
    if is_dual_head:
        _frm_p = args.mm_fusion_rgb_mask_p or 0.0
        _frm_extra = ""
        if _frm_p:
            _frm_fill = args.mm_fusion_rgb_mask_fill or "zero"
            _frm_extra = (f"（启动 epoch {args.mm_fusion_rgb_mask_epoch_start or 0}，"
                          f"fill={_frm_fill}）")
        print(f"  {'fusion_rgb_mask':<14} = {_frm_p}{_frm_extra}")

    check_route(args.route, args.pretrained)

    # ---- 标签来源改写（在自检之前，因为自检要读 data.yaml）----
    if args.label_from and args.label_from != "keep":
        if not apply_label_from(cfg["data"], args.label_from, dry_run=args.label_from_dry_run):
            print("\n[中止] 标签来源改写失败。")
            return 1

    # ---- 训练前自检 ----
    if args.preflight:
        print("\n" + "=" * 72)
        print("训练前自检")
        print("=" * 72)
        ok = run_preflight(cfg["data"])
        if not ok and not args.force:
            print("\n[中止] 自检未通过。修复后重试，或加 --force 强制继续。")
            return 1
        if not ok:
            print("\n[警告] 自检未通过，但 --force 已指定，继续训练。")

    # ---- 延迟导入，避免自检阶段被环境问题卡住 ----
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.device.split(",")[0])
    sys.path.insert(0, str(PROJ))

    from ultralytics import YOLOMM

    # 路线 A：从 YAML 构建（可用 scale 缩放网络宽度/深度）
    # 路线 B/C：以 YAML 构建结构，再加载 .pt 权重。
    #   注意：框架规定 `scale` 只能在"从 YAML 构建"时使用；
    #   若模型带 ckpt（从 .pt 载入），再传 scale 会直接抛
    #     ValueError: model_scale/scale can only be used when building a model from YAML.
    #   因此路线 B/C 下必须省略 scale —— .pt 里的结构已定型，
    #   缩放会造成权重与结构不匹配，报错本身是合理的保护。
    use_scale = args.route == "A"

    model_yaml = str(PROJ / cfg["model_yaml"]) if not Path(cfg["model_yaml"]).is_absolute() else cfg["model_yaml"]
    if not Path(model_yaml).exists():
        print(f"[错误] 模型配置不存在: {model_yaml}")
        return 1

    model = YOLOMM(model_yaml)

    # ---- 路线 B / C：加载预训练权重 ----
    if args.route in ("B", "C") and args.pretrained:
        print(f"\n[加载权重] {args.pretrained}")
        model.load(args.pretrained)

    # ---- 组装训练参数 ----
    train_kwargs = dict(
        data=cfg["data"],
        epochs=cfg["epochs"],
        batch=cfg["batch"],
        imgsz=cfg["imgsz"],
        close_mosaic=cfg["close_mosaic"],
        patience=cfg["patience"],
        save_period=cfg["save_period"],
        amp=cfg["amp"],
        device=args.device,
        cache=cfg["cache"],
        workers=cfg["workers"],
        resume=args.resume,
        exist_ok=True,
        project=str(PROJ / cfg["project"]),
        name=cfg["name"],
        # 以下为可选消融开关，完整训练保持默认关闭
        # modality='rgb',      # 模态消融（非必要不开启）
        # single_modal='rgb',  # 单模态训练（需对应 yaml）
        # loss_cls='bce',      # 分类损失: bce | focal | efl | qfl
        # loss_box='ciou',     # 回归损失: iou | giou | diou | ciou | siou | eiou | wiou | alphaiou
        # loss_dfl=True,       # DFL 开关
        # afss_enabled=True,   # AFSS 训练采样机制
    )
    if use_scale:
        train_kwargs["scale"] = cfg["scale"]
    else:
        print(f"\n[提示] 路线 {args.route} 使用 .pt 权重，已自动省略 scale='{cfg['scale']}'")
        print("       原因：scale 仅在使用 YAML 构建模型时有效；.pt 的网络结构已定型。")

    # 模态消融参数（仅在显式指定时传入，避免影响常规训练）
    if args.single_modal:
        train_kwargs["single_modal"] = args.single_modal
        print(f"\n[模态消融] single_modal='{args.single_modal}'（构建期单模态结构）")
        if args.single_modal == "x":
            print("           注意：'x' 对应红外模态。")
    if args.modality:
        train_kwargs["modality"] = args.modality
        print(f"[模态消融] modality='{args.modality}'（运行时消融）")

    # ---- 双头 + 融合分支超参透传（仅显式指定时传入）----
    dual_kwargs = {
        "mm_dual_w_rgb": args.mm_dual_w_rgb,
        "mm_dual_w_ir": args.mm_dual_w_ir,
        "mm_dual_w_fuse": args.mm_dual_w_fuse,
        "mm_dfs_weight": args.mm_dfs_weight,
        "mm_dfs_mode": args.mm_dfs_mode,
        "mm_dfs_temperature": args.mm_dfs_temperature,
        "mm_dual_consist_weight": args.mm_dual_consist_weight,
        # B1：融合分支 IR 坐标系头（仅 -b1 配置存在该头）
        "mm_dual_w_fuse_ir": args.mm_dual_w_fuse_ir,
        "mm_dual_w_fuse_ir_consist": args.mm_dual_w_fuse_ir_consist,
        # 路线二：融合颈 RGB 半边随机屏蔽
        "mm_fusion_rgb_mask_p": args.mm_fusion_rgb_mask_p,
        "mm_fusion_rgb_mask_epoch_start": args.mm_fusion_rgb_mask_epoch_start,
        "mm_fusion_rgb_mask_fill": args.mm_fusion_rgb_mask_fill,
    }
    passed = {k: v for k, v in dual_kwargs.items() if v is not None}
    if passed:
        train_kwargs.update(passed)
        print("\n[双头 + 融合分支] 超参：")
        for k, v in passed.items():
            print(f"  {k:<24} = {v}")
        if args.mm_dfs_weight is not None:
            if args.mm_dfs_weight > 0:
                print("  → DFSC 已开启；训练日志中的 last_dfs 应 > 0 且逐步下降")
            else:
                print("  → DFSC 已显式关闭（mm_dfs_weight=0）")

    # ---- 模态 dropout（B1-2：制造「单模态失效」训练样本）----
    # 默认值为 0.0（全关），正是 B1-1 在困难子集 A 组失效的直接原因：
    # 训练集里根本没有单模态失效帧，测试时自然无从泛化。
    if args.mm_modal_dropout_p is not None:
        if not 0.0 <= args.mm_modal_dropout_p < 1.0:
            print(f"[错误] --mm-modal-dropout 应在 [0, 1) 内，实得 {args.mm_modal_dropout_p}")
            return 1
        train_kwargs["mm_modal_dropout_p"] = args.mm_modal_dropout_p
        if args.mm_modal_dropout_p > 0:
            print(f"\n[模态 dropout] p={args.mm_modal_dropout_p}（已开启）")
            print("  作用：训练时随机遮挡单模态局部区域，迫使模型学会在模态失效时依赖另一路")
            print("  ⚠️ 本项改变了训练数据分布，与 B1-1 / A0-2 不再严格可比，需单独记录")
        else:
            print("\n[模态 dropout] p=0.0（显式关闭，与 B1-1 一致）")
    elif is_dual_head:
        print("\n[模态 dropout] 未指定 --mm-modal-dropout，使用默认 0.0（关闭）")
        print("  提示：困难子集全是单模态失效帧，若判据（A 组 fuse > 0.1）未达标，")
        print("        下一步应加 --mm-modal-dropout 0.3 重跑")

    # ---- 路线二：融合颈 RGB 半边随机屏蔽 ----
    # mm_* 参数不在 cfg/__init__.py 的 CFG_*_KEYS 白名单内，不受 get_cfg 的类型/
    # 范围校验保护，故必须在此手动校验，否则非法值会一路带到训练里才暴露。
    if args.mm_fusion_rgb_mask_p is not None:
        if not 0.0 <= args.mm_fusion_rgb_mask_p <= 1.0:
            print(f"[错误] --mm-fusion-rgb-mask 应在 [0, 1] 内，实得 {args.mm_fusion_rgb_mask_p}")
            return 1
        if args.mm_fusion_rgb_mask_epoch_start is not None and args.mm_fusion_rgb_mask_epoch_start < 0:
            print(f"[错误] --mm-fusion-rgb-mask-epoch-start 应 >= 0，"
                  f"实得 {args.mm_fusion_rgb_mask_epoch_start}")
            return 1
        if (args.mm_fusion_rgb_mask_epoch_start is not None
                and args.mm_fusion_rgb_mask_epoch_start >= cfg["epochs"]):
            print(f"[警告] --mm-fusion-rgb-mask-epoch-start="
                  f"{args.mm_fusion_rgb_mask_epoch_start} 不小于总 epochs="
                  f"{cfg['epochs']}，屏蔽将永远不会生效。")
        if not is_dual_head:
            print(f"[错误] 指定了路线二参数，但 --config 不是 dual-fusion / dual-fusion-b1"
                  f"（当前：{config_label}）。")
            print("       融合颈 Concat 仅存在于双头 + 融合分支架构中。")
            return 2
        if args.mm_fusion_rgb_mask_p > 0:
            print(f"\n[融合颈 RGB 屏蔽] p={args.mm_fusion_rgb_mask_p}（已开启）")
            print("  依据：诊断发现融合头存在「伪融合」—— 屏蔽融合颈 RGB 半边后 fuse 损失")
            print("        归零而 rgb/ir 头不变，说明融合分支的 IR 半边是近零通路。")
            print("  作用：训练时按概率切断融合分支的 RGB 支路，迫使 IR 通路获得梯度。")
            print("  ⚠️ 本项改变了训练时融合分支的输入分布，与 B1-1 / A0-2 不再严格可比，")
            print("     需单独记录实验名（已自动附加 -frm 后缀）。")
            print(f"  填充方式：{args.mm_fusion_rgb_mask_fill or 'zero'}；"
                  f"启动 epoch：{args.mm_fusion_rgb_mask_epoch_start or 0}")
            print("  判据：若 fuse 头 loss 从基线 ~0.05 升到 ~0.1 量级且 rgb 头 loss 不变，")
            print("        说明屏蔽生效；反之应检查日志中的「命中融合 Concat 层」告警。")
        else:
            print("\n[融合颈 RGB 屏蔽] p=0.0（显式关闭，与基线一致）")
    elif is_dual_head:
        print("\n[融合颈 RGB 屏蔽] 未指定 --mm-fusion-rgb-mask，使用默认 0.0（关闭）")

    if is_dual_head:
        if is_b1:
            print("\n[双头 + 融合分支 · B1] 四头权重均为 1.0，DFSC 关闭")
            print("  说明：第 4 头 fuse_ir 复用融合 neck 特征、以 IR 坐标系标签监督，")
            print("        使融合特征在两个坐标系下都必须独立成立。")
            print("  ⚠️ loss_items 由 9 项（3 分支 × 3）扩为 12 项（4 分支 × 3），")
            print("     下游按固定长度解析 val loss 列名 / results.csv 的代码需同步。")
        else:
            print("\n[双头 + 融合分支] 三头权重均为 1.0，DFSC 关闭")
            print("  提示：建议至少跑一次 --mm-dfs-weight 0.5 以评估 DFSC 贡献")

    # ---- 启动训练 ----
    print("\n" + "=" * 72)
    print("开始训练")
    print("=" * 72)
    model.train(**train_kwargs)

    out_dir = PROJ / cfg["project"] / cfg["name"]
    print("\n" + "=" * 72)
    print("训练完成")
    print("=" * 72)
    print(f"输出目录: {out_dir}")
    print(f"  最优权重: {out_dir / 'weights' / 'best.pt'}")
    print(f"  最后权重: {out_dir / 'weights' / 'last.pt'}")
    print(f"  指标曲线: {out_dir / 'results.csv'}")

    if is_dual_head:
        _n_branch = 4 if is_b1 else 3
        print(f"\n分模态指标（双头架构，一次推理 {_n_branch} 套 mAP）：")
        print("  metrics/rgb/metrics/mAP50-95(B)   ← rgb 头 vs RGB 标签")
        print("  metrics/ir/metrics/mAP50-95(B)    ← ir  头 vs IR  标签")
        print("  metrics/fuse/metrics/mAP50-95(B)  ← fuse 头 vs RGB 标签（论文主指标）")
        if is_b1:
            print("  metrics/fuse_ir/metrics/mAP50-95(B) ← fuse_ir 头 vs IR 标签（B1 新增）")
        print("  metrics/fusion_gain_over_rgb      ← 融合相对 RGB 的增益（应 > 0）")
        print("  metrics/fusion_gain_over_ir       ← 融合相对 IR  的增益（应 > 0）")
        print("\n  ⚠️ 报数注意：ir 头用 IR 坐标系标签（infrared.json），")
        print("     与 rgb/fuse 头的 RGB 坐标系标签不同源，三路 mAP 不可跨模态直接比较。")
        print("\n  自检要点（从训练日志确认）：")
        _branches = "[rgb, ir, fuse, fuse_ir]" if is_b1 else "[rgb, ir, fuse]"
        print(f"    - 出现 'DualHeadDetectionLoss: nc=.. branches={_branches}'")
        if is_b1:
            print("    - loss_items/loss_names 长度应为 12（4 分支 × 3），不是 9")
            print("    - fuse_ir 头必须拿到 bboxes_ir 监督；若其 loss 恒为 0，")
            print("      说明 data.yaml 缺 labels_ir 映射或标签目录为空")
        print("    - 出现 'IR labels: N images, ... dir=labels_ir'（双标签生效）")
        print("    - 若 dual_labels_configured=False，说明 data.yaml 缺 labels 映射，")
        print("      请用 --label-from dual 重新启动。")
    else:
        print("\n下一步（可选）：验证新模型下的跨模态配准是否依然达标")
        print("  1) 把 scripts/calib/run_fixed_predict.py 里的 WEIGHTS 改成上面的 best.pt")
        print("  2) python scripts/calib/run_fixed_predict.py --reg --mode affine --tag _full")
        print("  3) python scripts/calib/verify_align.py")
        print("\n  若框住率不达标，说明标定量里的模型偏置已变，需用新模型重新标定。")

    print("\n若要复现本次实验，等价命令：")
    _repro = ["python train_full.py", f"--route {args.route}"]
    if args.config:
        _repro.append(f"--config {args.config}")
    if args.pretrained:
        _repro.append(f"--pretrained {args.pretrained}")
    if args.single_modal:
        _repro.append(f"--single-modal {args.single_modal}")
    if args.modality:
        _repro.append(f"--modality {args.modality}")
    if args.label_from and args.label_from != "keep":
        _repro.append(f"--label-from {args.label_from}")
    for _k, _v in passed.items():
        _repro.append(f"--{_k.replace('_', '-')} {_v}")
    _repro.append(f"--name {cfg['name']}")
    print("  " + " ".join(_repro))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
