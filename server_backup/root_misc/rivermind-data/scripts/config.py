# -*- coding: utf-8 -*-
"""双光谱数据预处理与模型微调的统一配置。

所有路径、类别与超参集中在此，preprocess.py 与 finetune.py 均从此导入。
"""
from pathlib import Path

# 项目根目录（scripts 的上级目录）
ROOT = Path(__file__).resolve().parent.parent

# 原始数据集根目录
DATA_ROOT = ROOT / '数据集'

# E 盘数据集源根：Anti-UAV300（双光谱视频对）位于独立 E 盘，单独指定
DATA_ROOT_E = Path('E:/双光谱数据集/数据集')

# 各原始数据集位置
# Anti-UAV300（双光谱视频对）：按顺序探测，取第一个真实存在的目录
#   1) 项目根目录下的 Anti-UAV300/（服务器 / 简化布局常用）
#   2) 项目内 数据集/Anti-UAV数据集/双模数据集/Anti-UAV300（Windows C 盘副本）
#   3) E:/双光谱数据集/数据集/...（本地 E 盘源）
_ANTI_UAV300_CANDIDATES = [
    ROOT / 'Anti-UAV300',
    DATA_ROOT / 'Anti-UAV数据集' / '双模数据集' / 'Anti-UAV300',
    DATA_ROOT_E / 'Anti-UAV数据集' / '双模数据集' / 'Anti-UAV300',
]
ANTI_UAV300 = next((p for p in _ANTI_UAV300_CANDIDATES if p.exists()),
                   _ANTI_UAV300_CANDIDATES[0])
ANTI_UAV410_ZIP = DATA_ROOT / 'Anti-UAV数据集' / '红外模式的数据集' / 'Anti-UAV410' / 'Anti-UAV410.zip'
DUT_DET = DATA_ROOT / 'Anti-UAV数据集' / '可见光模式的数据集' / 'DUT Anti-UAV Detection and Tracking' / 'Detection'
SIRST_ZIP = DATA_ROOT / '泛化补充' / 'SIRST-UAVB.zip'
IRSTD_ZIP = DATA_ROOT / '泛化补充' / 'IRSTD-1k.zip'

# UAV-CB：双光谱无人机检测数据集（5 类背景场景 building/cloud/ground/powerline/vegetation）
# 可见光 1920x1080、红外 640x512，单类 drone，LabelMe JSON 逐帧标注，两模态各自独立标注
UAV_CB = DATA_ROOT / 'UAV-CB'

# 预处理输出目录（统一 YOLO 格式）。
# 注意：必须为无中文字符的绝对路径。OpenCV imwrite 不识别 Windows 中文路径，
# 项目目录 C:\Users\不如喝茶去\... 含中文会导致图片写盘失败（标签正常）。
OUT_ROOT = Path('D:/uav_data')

# UAV-CB 转换输出根目录：与 OUT_ROOT 分离，避免污染已备好的 Anti-UAV300 主数据集。
# 若确实要把 UAV-CB 并入主数据集，把 --out 指向 OUT_ROOT 即可（文件名前缀唯一，不会冲突）。
OUT_ROOT_UCB = Path('D:/uav_data_ucb')

# 解压缓存目录
TMP_ROOT = ROOT / 'tmp' / 'dataset_extract'

# 类别定义：无人机统一为 0（检测类仅有“无人机”一个前景类）
CLASSES = ['UAV']

# 视频抽帧间隔：每隔 frame_step 帧取 1 帧，控制样本规模、避免相邻帧过度冗余
FRAME_STEP = 5

# 图像级双光谱融合权重：fused = FUSE_ALPHA * visible + (1 - FUSE_ALPHA) * ir_gray3
FUSE_ALPHA = 0.5

# 目标图像尺寸（YOLO 训练输入，图像与标签均按此自重缩放，此处仅作记录）
IMG_SIZE = 640


# ---------------------------------------------------------------- 模型微调与部署
# 基线权重：ultralytics 首次运行会自动下载到本地；也可改为本地 ckpt 路径
BASE_WEIGHTS = 'yolov8n.pt'

# 训练超参
EPOCHS = 100          # 最大训练轮数
BATCH = 16            # 批大小（显存不足时下调）
WORKERS = 4           # 数据加载线程
DEVICE = 0            # GPU 编号；无 GPU 时脚本自动回退到 cpu
LR0 = 0.01            # 初始学习率
PATIENCE = 20         # 早停耐心（验证指标不再提升的轮数）

# 运行输出目录（训练权重、日志、指标均写在此）
RUNS_ROOT = ROOT / 'runs'

# 部署导出（RK3588）
EXPORT_FORMAT = 'onnx'   # 部署中间格式
EXPORT_HALF = True       # 是否导出 FP16
EXPORT_INT8 = False      # 是否做 INT8 量化（需 rknn-toolkit2 + 标定集）
EXPORT_IMGSZ = 640       # 导出固定输入尺寸（端侧推理需静态或半动态）
RKNN_PLATFORM = 'rk3588'