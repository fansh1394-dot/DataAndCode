# -*- coding: utf-8 -*-
"""生成 Kaggle 训练 Notebook 模板（scripts/kaggle_train_dual_fusion.ipynb）。

为什么用生成器而不是手写 .ipynb
------------------------------
ipynb 是 JSON，手写多行代码需要逐行转义，极易出错且难以维护。
本脚本把每个 cell 写成普通 Python/markdown 字符串，再交给 json.dump 序列化，
改模板时只需改这里的字符串。

用法::

    python scripts\\build_kaggle_notebook.py

产物::

    scripts/kaggle_train_dual_fusion.ipynb

注意：如果你后来直接在 Kaggle / Jupyter 里改了 ipynb，就不要再跑本脚本，
      否则会被这里的版本覆盖。
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "kaggle_train_dual_fusion.ipynb"


def md(text: str) -> dict:
    """构造 markdown cell。"""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    """构造 code cell（未执行状态）。"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


cells = []

# --------------------------------------------------------------------------- #
# 0. 标题与前置准备
# --------------------------------------------------------------------------- #
cells.append(md(r"""
# 双光谱双头融合模型 · Kaggle 训练模板

架构由配置区的 `CONFIG` 决定，跑之前先确认它：

| `CONFIG` | 分支 | loss_items | 用途 |
|---|---|---|---|
| `dual-fusion` | rgb / ir / fuse | 9 | A0-x 基线、A0-3 消融 |
| `dual-fusion-b1` | rgb / ir / fuse / **fuse_ir** | 12 | **B1 系列（双坐标系监督）** |

三路/四路独立监督，其中 RGB 头与融合头用 `labels/`（visible.json），
IR 头与 `fuse_ir` 头用 `labels_ir/`（infrared.json）。

> **B1 是什么**：给融合分支再加一个检测头 `fuse_ir`，复用同一组融合 neck 特征，
> 但用 **IR 坐标系**的标签监督它。这样融合特征必须在两个坐标系下都独立成立，
> 而不是只对 RGB 坐标系过拟合。B1-1 只加 `fuse_ir`（L2 监督）；
> 两头预测一致性约束（L3-b）属 B1-2，本模板里 `FUSE_IR_CONSIST_WEIGHT` 保持 0.0。

---

## 一、跑之前：准备两个 Kaggle Dataset

Kaggle 的 `/kaggle/input` 只读、`/kaggle/working` 有 20 GB 输出配额，
所以数据和代码都走 Dataset 挂载，训练产物才写进 working。

### 1) 代码仓库（约 166 MB）

```powershell
# 本地 PowerShell。只复制代码，排除历史训练输出
$src = "c:\Users\不如喝茶去\Desktop\双光谱毕设\MutilModel_3485988898"
$dst = "D:\kaggle_upload\mutilmodel-code\MutilModel_3485988898"
robocopy $src $dst /E /XD ResTest logs __pycache__ .git .idea /XF *.pyc
# robocopy 返回码 1/2/3 表示"已成功复制"，不是报错

cd D:\kaggle_upload\mutilmodel-code
kaggle datasets init -p .
# 编辑生成的 dataset-metadata.json：id 改为 <你的Kaggle用户名>/mutilmodel-code
kaggle datasets create -p .
```

### 2) 数据集（4.7 GB / 22 万个文件）

**方式 A（推荐，默认）**：打成单个 tar 上传，Notebook 里解压到本地盘，训练 IO 稳定。
`D:\uav_data` 下另有 `_vis/ _calib/ demo_frames/ demo_videos/ .yolo_cfg/` 等可视化与调试产物
（约 29 MB），与训练无关，打包时排除。

```powershell
New-Item -ItemType Directory -Force D:\kaggle_upload\uav-data-dual-labels | Out-Null
tar -cf D:\kaggle_upload\uav-data-dual-labels\uav_data.tar -C D:\uav_data `
    --exclude=./_vis --exclude=./_calib --exclude=./demo_frames `
    --exclude=./demo_videos --exclude=./.yolo_cfg .

cd D:\kaggle_upload\uav-data-dual-labels
kaggle datasets init -p .
kaggle datasets create -p .
```

**方式 B**：整目录上传，Notebook 直接读 `/kaggle/input`，省掉解压与磁盘占用，
但 Kaggle 首次挂载要展开 22 万个文件，启动更慢。

```powershell
robocopy D:\uav_data D:\kaggle_upload\uav-data-mount\uav_data /E `
    /XD _vis _calib demo_frames demo_videos .yolo_cfg
cd D:\kaggle_upload\uav-data-mount
kaggle datasets init -p .
kaggle datasets create -p .
```

> 上传完成后，把两个 Dataset 的 slug 填进下面的**配置区**（第 1 个代码 cell）。
> 数据按 `images/ images_ir/ labels/ labels_ir/ data.yaml` 的现有结构上传即可，
> 不要提前拆包或改名。

---

## 二、Notebook 设置

| 项 | 取值 |
|---|---|
| Accelerator | **GPU T4 x2** 或 **GPU P100**（单卡训练，`device=0`） |
| Internet | 关闭（不需要联网） |
| Persistence | 关闭（训练产物靠 Output 保存） |

## 三、执行顺序

依次运行下面的代码 cell。第一次跑 `MODE="fresh"`；
若被 12 小时上限打断，新建 session 后把**上一次的 Output 挂载为 Input**，
设 `MODE="resume"` 再跑一次即可接着训练。
"""))

# --------------------------------------------------------------------------- #
# 1. 配置区
# --------------------------------------------------------------------------- #
cells.append(md("## 1. 配置区\n\n**只有这一段需要改。**"))
cells.append(code(r'''
# ============================================================
# 配置区
# ============================================================
CODE_SLUG = "mutilmodel-code"          # 代码仓库 Dataset 的 slug（尚未上传，传好后改）
DATA_SLUG = "uav-data"                 # 图像+标签 数据 Dataset 的 slug（Owener: senhuafan）

DATA_MODE = "mount"                    # "mount"=直读 /kaggle/input（你已整目录上传 uav-data）
DATA_TAR  = "uav_data.tar"             # 仅 DATA_MODE="tar" 时才用到：tar 包名（位于 DATA_SLUG 根目录）

# ---- 架构开关：决定跑三头（rgb/ir/fuse）还是四头（+fuse_ir）----
#   "dual-fusion"    三头，9 项 loss，A0-x 系列基线
#   "dual-fusion-b1" 四头（新增 fuse_ir，用 IR 坐标系标签监督），12 项 loss，B1 系列
CONFIG     = "dual-fusion-b1"          # ← 跑 B1 就保持 b1；只跑基线改回 "dual-fusion"

RUN_NAME   = "abl_B1-1_dual_ir_head"   # 训练输出目录名 -> ResTest/<RUN_NAME>
EPOCHS     = 60                        # 本次 session 的轮数（务必留足余量，12h 是硬上限）
BATCH      = None                      # None=按显存自动（T4/P100≈16，L4≈32）；OOM 就手动写 8
WORKERS    = None                      # None=按 CPU 核数自动（Kaggle 一般 4 核）
DFS_WEIGHT = 0.5                       # DFSC 权重；0.0=关闭（消融 A0-3）

# ---- B1 专属权重（仅 CONFIG="dual-fusion-b1" 时生效）----
FUSE_IR_WEIGHT = 1.0                   # L2：fuse_ir 头 ↔ IR 坐标系标签的损失权重
FUSE_IR_CONSIST_WEIGHT = 0.0           # L3-b：两头预测一致性权重；B1-1 保持 0.0，B1-2 才开

MODE = "fresh"                         # "fresh"=从头训｜"resume"=接着上次中断｜"extend"=以 best.pt 再训更多轮
PREV_OUTPUT_SLUG = ""                  # MODE=resume/extend 时，填上一版 Output 的 slug
EXTEND_EPOCHS = 150                    # MODE="extend" 时的总轮数

MAX_HOURS = 11.0                       # 软保护：超时主动停训，避免被 12h 硬杀来不及保存

IS_B1 = CONFIG.endswith("-b1")
print("RUN_NAME =", RUN_NAME, "| CONFIG =", CONFIG, "| B1 =", IS_B1,
      "| DATA_MODE =", DATA_MODE, "| MODE =", MODE)
if IS_B1:
    print(f"B1 参数：fuse_ir 权重 {FUSE_IR_WEIGHT} | 一致性权重 {FUSE_IR_CONSIST_WEIGHT}"
          "（B1-1 应为 0.0；开一致性属 B1-2）")
'''))

# --------------------------------------------------------------------------- #
# 2. 环境自检
# --------------------------------------------------------------------------- #
cells.append(md("""## 2. 环境自检

确认 GPU 可用、显存够用、磁盘够用，并补齐 `polars` / `ultralytics-thop`。

> **注意**：这里**绝不能** `pip install ultralytics` —— 本项目用的是仓库内置的
> 修改版 ultralytics（新增了双头 + 融合分支），装了官方版会直接覆盖掉。"""))
cells.append(code(r'''
import os, sys, glob, time, shutil, subprocess, importlib.util
from pathlib import Path

def sh(cmd, cwd=None, check=True):
    """回显并执行 shell 命令。"""
    print("$", " ".join(map(str, cmd)))
    return subprocess.run(cmd, cwd=cwd, check=check)

def pick_dir(*cands):
    """返回第一个可写目录（优先本地临时盘，避开 /kaggle/working 的 20 GB 输出配额）。"""
    for c in cands:
        try:
            os.makedirs(c, exist_ok=True)
            probe = os.path.join(c, ".__probe")
            Path(probe).write_text("ok", encoding="utf-8")
            os.remove(probe)
            return c
        except Exception:
            continue
    return cands[-1]

# ---- GPU ----
import torch
assert torch.cuda.is_available(), "未检测到 GPU：请在 Settings → Accelerator 选择 GPU"
gpus = [(torch.cuda.get_device_name(i),
         torch.cuda.get_device_properties(i).total_memory / 1024 ** 3)
        for i in range(torch.cuda.device_count())]
for i, (name, mem) in enumerate(gpus):
    print(f"GPU{i}: {name}  {mem:.1f} GB")
print("torch", torch.__version__, "| cuda", torch.version.cuda)
VRAM = gpus[0][1]

# ---- 自动参数 ----
if BATCH is None:
    BATCH = 8 if VRAM < 12 else (16 if VRAM < 20 else 32)
if WORKERS is None:
    WORKERS = max(2, min(4, os.cpu_count() or 4))
print(f"\n自动参数：batch={BATCH}  workers={WORKERS}（显存 {VRAM:.1f} GB）")

# ---- 磁盘 ----
TMP = pick_dir("/kaggle/temp", "/kaggle/working")
print("\n临时工作盘：", TMP)
for p in ("/kaggle/input", "/kaggle/working", "/kaggle/temp"):
    if os.path.isdir(p):
        u = shutil.disk_usage(p)
        print(f"  {p:<16} 总 {u.total / 2**30:6.1f} GB | 可用 {u.free / 2**30:6.1f} GB")

# ---- 依赖补齐（--no-deps 保证不会连带装上官方 ultralytics）----
NEED = [("polars", "polars"), ("thop", "ultralytics-thop")]
missing = [pkg for mod, pkg in NEED if importlib.util.find_spec(mod) is None]
if missing:
    print("\n补装依赖：", missing)
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *missing])
else:
    print("\n依赖齐备（polars / ultralytics-thop 均已存在）")
'''))

# --------------------------------------------------------------------------- #
# 3. 定位输入
# --------------------------------------------------------------------------- #
cells.append(md("""## 3. 定位挂载的 Dataset

Kaggle 会把 slug 里的 `-` 规整成目录名，这里用模糊匹配自动定位，
省得手抄 `/kaggle/input/xxx` 的完整路径。"""))
cells.append(code(r'''
def find_input(keyword):
    """在 /kaggle/input 下按 slug 关键词定位 Dataset 目录。

    Kaggle 挂载路径有两种形态:
      /kaggle/input/<slug>/                     # 标准, slug 在最外层
      /kaggle/input/datasets/<owner>/<slug>/    # 部分引入方式, slug 在多级目录里
    这里递归收集所有目录, 取 basename 归一化后含关键字的, 路径最短者优先
    (通常就是挂载根那一层, 交给后面的 find_data_root 再往下找 images/ 等)。
    """
    key = keyword.lower().replace("-", "").replace("_", "")
    hits = []
    for root, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for d in dirs:
            name = d.lower().replace("-", "").replace("_", "")
            if key and (key == name or key in name):
                hits.append(os.path.join(root, d))
    if not hits:
        return None
    hits.sort(key=len)     # 路径最短者优先
    return hits[0]

print("已挂载的 Input：")
for p in sorted(glob.glob("/kaggle/input/*")):
    print("  ", p)

CODE_MOUNT = find_input(CODE_SLUG)
DATA_MOUNT = find_input(DATA_SLUG)
print("\nCODE_MOUNT =", CODE_MOUNT)
print("DATA_MOUNT =", DATA_MOUNT)

assert CODE_MOUNT, f"没找到代码 Dataset（关键词 '{CODE_SLUG}'），请检查配置或右侧 Input 面板"
assert DATA_MOUNT, f"没找到数据 Dataset（关键词 '{DATA_SLUG}'），请检查配置或右侧 Input 面板"
'''))

# --------------------------------------------------------------------------- #
# 4. 准备代码
# --------------------------------------------------------------------------- #
cells.append(md("""## 4. 准备代码

把仓库复制到本地盘（**不放进 `/kaggle/working`**，这样 Output 里只有训练产物），
然后强制 `import` 到仓库内置的 ultralytics fork。"""))
cells.append(code(r'''
def find_repo(base, max_depth=2):
    """定位仓库根：同时含 train_full.py 与 ultralytics/ 的目录。"""
    base_depth = base.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(base):
        if "train_full.py" in files and os.path.isdir(os.path.join(root, "ultralytics")):
            return root
        if root.count(os.sep) - base_depth >= max_depth:
            dirs[:] = []
    return None

REPO_SRC = find_repo(CODE_MOUNT)
if not REPO_SRC:
    # Kaggle CLI 2.x 用 --dir-mode zip 上传时, 挂载的是 .zip 而非目录, 先解压再找
    zips = sorted(glob.glob(os.path.join(CODE_MOUNT, "**", "*.zip"), recursive=True))
    assert zips, f"代码 Dataset 里既没找到仓库目录, 也没有 .zip 包:\n  {CODE_MOUNT}"
    zip_src = zips[0]
    print("挂载的是 zip 包, 先解压:", zip_src)
    zip_dir = os.path.join(TMP, "code_zip")
    os.makedirs(zip_dir, exist_ok=True)
    import zipfile
    with zipfile.ZipFile(zip_src) as zf:
        zf.extractall(zip_dir)
    REPO_SRC = find_repo(zip_dir, max_depth=3)
    assert REPO_SRC, f"解压后仍未找到仓库根(train_full.py + ultralytics/): {zip_dir}"
    print("解压后仓库源目录：", REPO_SRC)
else:
    print("仓库源目录：", REPO_SRC)

CODE_DIR = os.path.join(TMP, "code")
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "ResTest", "logs", ".git", ".idea", "*.log")
shutil.copytree(REPO_SRC, CODE_DIR, dirs_exist_ok=True, ignore=IGNORE)
print("代码已就位：", CODE_DIR)

# ---- 让仓库内置 fork 优先于 Kaggle 镜像可能自带的 ultralytics ----
sys.modules.pop("ultralytics", None)
sys.path.insert(0, CODE_DIR)
import ultralytics

print("\nultralytics 版本：", ultralytics.__version__)
print("ultralytics 路径：", ultralytics.__file__)
assert os.path.realpath(CODE_DIR) in os.path.realpath(ultralytics.__file__), (
    "import 到的不是仓库内置 ultralytics —— 检查 sys.path 顺序或 Kaggle 镜像预装包")

from ultralytics.models.yolo.model import YOLOMM
print("YOLOMM 可用：", YOLOMM is not None)
assert YOLOMM is not None, "仓库内置 ultralytics 未能导出 YOLOMM，代码复制不完整？"
'''))

# --------------------------------------------------------------------------- #
# 5. 准备数据
# --------------------------------------------------------------------------- #
cells.append(md("""## 5. 准备数据

`tar` 模式解压到本地盘；`mount` 模式直接定位 `/kaggle/input` 下的数据目录。

无论哪种模式，都会另写一份**可写的 `data.yaml` 副本**（`/kaggle/input` 只读，
且原文件里的 `path:` 是本地 Windows 路径，必须改成 Kaggle 路径）。"""))
cells.append(code(r'''
def find_data_root(base):
    """定位含 images/ 与 labels_ir/ 的那一层目录。"""
    cands = [base] + [os.path.join(base, d) for d in sorted(os.listdir(base))
                      if os.path.isdir(os.path.join(base, d))]
    for c in cands:
        if os.path.isdir(os.path.join(c, "images")) and os.path.isdir(os.path.join(c, "labels_ir")):
            return c
    raise FileNotFoundError(f"{base} 下未找到同时含 images/ 与 labels_ir/ 的目录")

if DATA_MODE == "tar":
    DATA_ROOT = os.path.join(TMP, "uav_data")
    tar_path = os.path.join(DATA_MOUNT, DATA_TAR)
    assert os.path.exists(tar_path), f"未找到数据包：{tar_path}"
    flag = os.path.join(DATA_ROOT, ".extracted")
    if os.path.exists(flag):
        print("数据已解压过，跳过：", DATA_ROOT)
    else:
        os.makedirs(DATA_ROOT, exist_ok=True)
        t0 = time.time()
        print(f"解压 {tar_path} -> {DATA_ROOT}（4.7 GB / 22 万文件，需数分钟）")
        sh(["tar", "-xf", tar_path, "-C", DATA_ROOT])
        Path(flag).write_text("ok", encoding="utf-8")
        print(f"解压完成，用时 {time.time() - t0:.0f}s")
else:
    DATA_ROOT = find_data_root(DATA_MOUNT)

print("DATA_ROOT =", DATA_ROOT)
print("子目录：", sorted(d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))))

# ---- 写可写的 data.yaml 副本：只改 path 行，其余注释与结构原样保留 ----
CFG_YAML = os.path.join(TMP, "data_kaggle.yaml")
lines = []
for ln in Path(os.path.join(DATA_ROOT, "data.yaml")).read_text(encoding="utf-8").splitlines():
    if ln.strip().startswith("path:"):
        ln = f"path: {DATA_ROOT}    # 由 Kaggle 模板改写"
    lines.append(ln)
Path(CFG_YAML).write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n配置副本：", CFG_YAML)
print("-" * 60)
print("\n".join(l for l in lines if l.strip() and not l.strip().startswith("#")))
print("-" * 60)
'''))

# --------------------------------------------------------------------------- #
# 6. 数据自检
# --------------------------------------------------------------------------- #
cells.append(md("""## 6. 数据自检

三件事：**双标签映射在位**、**四路文件 1:1**、**标签非空**。

双标签映射是双头架构的命门 —— 缺了 `labels.ir` 时数据层会**静默降级**为单标签，
IR 头拿不到监督却不报错，训练能跑完但结果无意义。"""))
cells.append(code(r'''
import yaml

cfg = yaml.safe_load(Path(CFG_YAML).read_text(encoding="utf-8"))
print("path      :", cfg.get("path"))
print("modality  :", cfg.get("modality"))
print("labels    :", cfg.get("labels"))
print("channels/Xch/nc:", cfg.get("channels"), cfg.get("Xch"), cfg.get("nc"))

assert isinstance(cfg.get("labels"), dict), "data.yaml 缺 labels 映射，双头训练会静默降级"
assert cfg["labels"].get("ir") == "labels_ir", f"labels.ir 应为 labels_ir，实际 {cfg['labels'].get('ir')}"
assert cfg["labels"].get("rgb") == "labels", f"labels.rgb 应为 labels，实际 {cfg['labels'].get('rgb')}"

def n_files(d):
    """只数一层文件（22 万文件用 glob 会明显变慢）。"""
    try:
        return sum(1 for e in os.scandir(d) if e.is_file())
    except FileNotFoundError:
        return 0

print(f"\n{'split':<8}{'images':>9}{'images_ir':>11}{'labels':>9}{'labels_ir':>11}")
for split in ("train", "val", "test"):
    counts = tuple(n_files(os.path.join(DATA_ROOT, sub, split))
                   for sub in ("images", "images_ir", "labels", "labels_ir"))
    print(f"{split:<8}{counts[0]:>9}{counts[1]:>11}{counts[2]:>9}{counts[3]:>11}")
    assert len(set(counts)) == 1, (
        f"{split} 四路数量不一致 {counts} —— 双标签必须与图像严格 1:1，"
        "请回本地跑 scripts/gen_labels_ir.py 修复后重新上传")

sample = sorted(glob.glob(os.path.join(DATA_ROOT, "labels", "train", "*.txt")))[0]
stem = Path(sample).stem
print("\n样例 RGB 标签：", Path(sample).name, "->", Path(sample).read_text(encoding="utf-8").strip() or "(空=负样本)")
print("同帧 IR  标签：", (Path(DATA_ROOT) / "labels_ir" / "train" / f"{stem}.txt").name, "->",
      (Path(DATA_ROOT) / "labels_ir" / "train" / f"{stem}.txt").read_text(encoding="utf-8").strip() or "(空=负样本)")
print("\n数据自检通过。")
'''))

# --------------------------------------------------------------------------- #
# 7. 续训准备
# --------------------------------------------------------------------------- #
cells.append(md("""## 7. 续训准备（仅 `MODE=resume` / `extend` 需要）

把上一版 Output 里的 `kaggle_out/<RUN_NAME>/` 恢复回 `ResTest/<RUN_NAME>/`。

续训靠 ultralytics 的 `get_latest_run()` —— 它在**当前工作目录下递归找最新的
`last*.pt`**。所以必须保证只有目标 run 的权重在场，路径也要与上次一致。"""))
cells.append(code(r'''
if MODE == "fresh":
    print("MODE=fresh，跳过续训准备")
else:
    assert PREV_OUTPUT_SLUG, "MODE=resume/extend 必须填 PREV_OUTPUT_SLUG（上一版 Output 的 slug）"
    prev = find_input(PREV_OUTPUT_SLUG)
    assert prev, f"没找到上一版 Output：{PREV_OUTPUT_SLUG}（Add Input → Your Work 里挂载）"
    print("上一版 Output：", prev)

    src_run = None
    for cand in glob.glob(os.path.join(prev, "**", RUN_NAME), recursive=True):
        if os.path.isdir(os.path.join(cand, "weights")):
            src_run = cand
            break
    assert src_run, f"{prev} 下没找到 {RUN_NAME}/weights/，挂载的 Output 可能不对"
    print("恢复自：", src_run)

    dst_run = os.path.join(CODE_DIR, "ResTest", RUN_NAME)
    shutil.copytree(src_run, dst_run, dirs_exist_ok=True)
    print("已恢复到：", dst_run)
    print("权重文件：", sorted(os.listdir(os.path.join(dst_run, "weights"))))

    # 清掉其它 run 的 last.pt，避免 get_latest_run() 找错对象
    keep = os.path.realpath(os.path.join(dst_run, "weights", "last.pt"))
    for p in glob.glob(os.path.join(CODE_DIR, "**", "last*.pt"), recursive=True):
        if os.path.realpath(p) != keep:
            os.remove(p)
            print("清理干扰权重：", os.path.relpath(p, CODE_DIR))
'''))

# --------------------------------------------------------------------------- #
# 8. 训练前自检
# --------------------------------------------------------------------------- #
cells.append(md("""## 8. 训练前自检（可选）

跑 `tools/preflight_train.py`，确认模型能构建、标签能加载、双标签生效。
失败只提示、不阻断（Kaggle 环境与服务器略有差异，个别告警可以忽略）。"""))
cells.append(code(r'''
RUN_PREFLIGHT = True   # resume 时若上次已通过，可设为 False 省时间

if RUN_PREFLIGHT:
    r = subprocess.run([sys.executable, "tools/preflight_train.py", "--data", CFG_YAML],
                       cwd=CODE_DIR)
    print("\npreflight returncode =", r.returncode,
          "（非 0 只作提示，训练仍会继续）")
else:
    print("已跳过 preflight")
'''))

# --------------------------------------------------------------------------- #
# 9. 训练
# --------------------------------------------------------------------------- #
cells.append(md("""## 9. 启动训练

关键参数：`--config`（取配置区的 `CONFIG`）、`--label-from keep`（双标签映射已写进配置副本，
保持不动）、`--mm-dfs-weight`；跑 B1 时会自动追加
`--mm-dual-w-fuse-ir` 与 `--mm-dual-w-fuse-ir-consist`。

`--label-from keep` 而不是 `dual`，是因为上一个 cell 已经把正确的映射写好了，
再让脚本改写一次反而可能覆盖掉 Kaggle 路径下的配置。

**12 小时上限**：`MAX_HOURS=11` 会主动停训并保留 `last.pt`，
下个 session 用 `MODE="resume"` 接着跑。中途被打断最多丢一个 epoch。

**B1 提醒**：`fuse_ir` 头必须真的拿到 `bboxes_ir` 监督。若日志里
`fuse_ir` 的 loss 恒为 0，或没出现 `branches=[rgb, ir, fuse, fuse_ir]`，
说明配置或代码没同步 —— 本 cell 末尾的自检会报出来。"""))
cells.append(code(r'''
LOG = os.path.join(TMP, f"train_{RUN_NAME}.log")

cmd = [sys.executable, "train_full.py"]
if MODE == "extend":
    best_pt = os.path.join(CODE_DIR, "ResTest", RUN_NAME, "weights", "best.pt")
    assert os.path.exists(best_pt), f"extend 需要 best.pt：{best_pt}"
    cmd += ["--route", "C", "--pretrained", best_pt, "--epochs", str(EXTEND_EPOCHS)]
else:
    cmd += ["--route", "A", "--epochs", str(EPOCHS)]

cmd += [
    "--config", CONFIG,
    "--label-from", "keep",       # 双标签映射已在 data.yaml 副本里写好，不要改
    "--data", CFG_YAML,
    "--imgsz", "640",
    "--batch", str(BATCH),
    "--workers", str(WORKERS),
    "--device", "0",
    "--cache", "none",
    "--name", RUN_NAME,
    "--mm-dfs-weight", str(DFS_WEIGHT),
]
if IS_B1:
    # B1：四头（rgb/ir/fuse/fuse_ir）。L2 权重此处透传；
    # 一致性权重（L3-b）在 B1-1 保持 0.0，到 B1-2 才调大。
    cmd += [
        "--mm-dual-w-fuse-ir", str(FUSE_IR_WEIGHT),
        "--mm-dual-w-fuse-ir-consist", str(FUSE_IR_CONSIST_WEIGHT),
    ]
if MODE == "resume":
    cmd += ["--resume"]

print("训练命令：\n  " + " ".join(cmd) + "\n")

env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
t0 = time.time()
p = subprocess.Popen(cmd, cwd=CODE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)

with open(LOG, "w", encoding="utf-8") as f:
    for line in p.stdout:
        print(line, end="")
        f.write(line)
        f.flush()
        if time.time() - t0 > MAX_HOURS * 3600:
            print(f"\n[守护] 已运行 {MAX_HOURS} h，主动停训以保留 last.pt。"
                  f"下个 session 设 MODE=\"resume\" 接着跑。")
            p.terminate()
            try:
                p.wait(timeout=180)
            except subprocess.TimeoutExpired:
                p.kill()
            break
    else:
        p.wait()

print(f"\n进程结束：returncode={p.returncode}，用时 {(time.time() - t0) / 3600:.2f} h")
print("日志：", LOG)

# ---- 从日志确认双头 / 双标签真的生效了（静默降级会在这里露馅）----
txt = Path(LOG).read_text(encoding="utf-8", errors="replace")
probes = [
    ("DualHeadDetectionLoss", "双头损失已启用"),
    ("IR labels:", "IR 标签已加载"),
    ("dual_labels_configured=True", "双标签模式已确认"),
]
if IS_B1:
    # B1 独有：第 4 头 fuse_ir 必须在场。缺了它说明 YAML 没换成 -b1，
    # 或仓库代码没同步（老的 dual_head.py 不认识 fuse_ir_detect）。
    probes += [
        ("branches=[rgb, ir, fuse, fuse_ir]", "四分支已构建（fuse_ir 在场）"),
        ("fuse_ir_detect=1", "YAML 中 fuse_ir 头已开启"),
    ]
for probe, note in probes:
    hit = probe in txt
    print(f"  [{'OK ' if hit else '!! '}] {note}  (关键词: {probe})")

bad = []
if "dual_labels_configured=False" in txt or "IR labels:" not in txt:
    bad.append("日志里没有双标签生效的证据，IR 头很可能没拿到监督。")
if IS_B1:
    if "branches=[rgb, ir, fuse, fuse_ir]" not in txt:
        bad.append("日志里没看到四分支，fuse_ir 头没建起来 —— 检查 CONFIG 是否为 dual-fusion-b1。")
    if "GradScaler" in txt and "total_loss" not in txt:
        bad.append("没看到训练损失输出，训练可能没真正开始。")
else:
    if "branches=[rgb, ir, fuse]" not in txt and "DualHeadDetectionLoss" in txt:
        print("  [提示] 未匹配到三分支字样，你若跑的确实是 dual-fusion 可忽略。")

if bad:
    print("\n[警告] 以下检查未通过：")
    for b in bad:
        print("  -", b)
    print(f"\n        当前 CONFIG={CONFIG}，先确认它就是你要跑的架构，")
    print("        再核对 data.yaml 副本的 labels 映射与代码是否已同步到 Kaggle。")
else:
    print(f"\n自检通过：CONFIG={CONFIG}（{'四头 B1' if IS_B1 else '三头基线'}）已正确生效。")
'''))

# --------------------------------------------------------------------------- #
# 10. 结果汇总与保存
# --------------------------------------------------------------------------- #
cells.append(md("""## 10. 结果汇总与产物保存

读 `results.csv` 汇总各路 mAP 与融合增益，再把权重/日志搬到
`/kaggle/working/kaggle_out/`（只有这里的内容会被保存成 Output）。
跑 B1 时会额外打印 `fuse_ir` 头的指标，并附上困难子集基线（A 组 fuse ≈ 0.0011）作对照。

**报数注意**：IR 头与 `fuse_ir` 头用 IR 坐标系标签（infrared.json），rgb/fuse 头用 RGB
坐标系标签，两者不同源 —— 各路 mAP **不可跨模态直接比大小**，只能说"各自模态内融合是否更优"。"""))
cells.append(code(r'''
import csv

run_dir = os.path.join(CODE_DIR, "ResTest", RUN_NAME)
print("run 目录：", run_dir, "| 存在：", os.path.isdir(run_dir))
assert os.path.isdir(run_dir), "没找到训练输出目录，训练可能没真正启动"

csv_path = os.path.join(run_dir, "results.csv")
if os.path.exists(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    print(f"\n已完成 {len(rows)} 个 epoch（最后一轮 epoch = {rows[-1].get('epoch', '?')}）")

    keys = [k for k in rows[-1] if "mAP50-95(B)" in k or "fusion_gain" in k]
    print("\n最后一轮分模态指标：")
    for k in keys:
        v = rows[-1][k]
        try:
            print(f"  {k:<36} {float(v):.5f}")
        except (TypeError, ValueError):
            print(f"  {k:<36} {v}")

    if IS_B1:
        # B1 的关键读法：fuse_ir 头是「融合特征在 IR 坐标系下是否成立」的探针，
        # 它的 mAP 决定了困难子集（RGB 失效帧）上的鲁棒性上限。
        fir = [k for k in keys if "fuse_ir" in k]
        if fir:
            print("\nB1 关注项（fuse_ir 头）：")
            for k in fir:
                print(f"  {k:<36} {float(rows[-1][k]):.5f}")
            print("  对照基线：困难子集 A 组 fuse mAP50 ≈ 0.0011（几乎归零）")
        else:
            print("\n[警告] results.csv 里没有 fuse_ir 列 —— 说明这轮实际跑的是三头，")
            print("        或训练时用了旧的 dual_loss.py（未导出 fuse_ir 指标）。")

    def best_of(key):
        vals = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
        return max(vals) if vals else None

    print("\n历史最优（按轮次取最大）：")
    for k in keys:
        b = best_of(k)
        if b is not None:
            print(f"  {k:<36} {b:.5f}")
else:
    print("尚无 results.csv —— 训练刚开始就中断了？")

# ---- 搬到 /kaggle/working，Output 才会保存 ----
OUT = os.path.join("/kaggle/working", "kaggle_out", RUN_NAME)
os.makedirs(OUT, exist_ok=True)
for rel in ("weights", "results.csv", "results.png", "args.yaml", "confusion_matrix.png"):
    s = os.path.join(run_dir, rel)
    if os.path.isdir(s):
        shutil.copytree(s, os.path.join(OUT, rel), dirs_exist_ok=True)
    elif os.path.exists(s):
        shutil.copy2(s, os.path.join(OUT, rel))
if os.path.exists(LOG):
    shutil.copy2(LOG, os.path.join(OUT, "train.log"))

total = 0
print("\n已保存到 Output：", OUT)
for root, _, files in os.walk(OUT):
    for fn in sorted(files):
        p = os.path.join(root, fn)
        mb = os.path.getsize(p) / 2 ** 20
        total += mb
        print(f"  {os.path.relpath(p, OUT):<44} {mb:8.1f} MB")
print(f"  合计 {total:.1f} MB（/kaggle/working 配额 20 GB）")
'''))

# --------------------------------------------------------------------------- #
# 11. 打包
# --------------------------------------------------------------------------- #
cells.append(code(r'''
import zipfile

RUN_DIR_OUT = os.path.join("/kaggle/working", "kaggle_out", RUN_NAME)
zip_path = os.path.join("/kaggle/working", "kaggle_out", f"{RUN_NAME}.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(RUN_DIR_OUT):
        for fn in files:
            p = os.path.join(root, fn)
            z.write(p, os.path.relpath(p, os.path.dirname(RUN_DIR_OUT)))

print("已打包：", zip_path, f"{os.path.getsize(zip_path) / 2 ** 20:.1f} MB")
print("下载位置：右侧 Output 面板 -> kaggle_out/")
print("\n下一步（若还需继续训练）：")
print("  1) Save Version（右上角）把本次 Output 存下来")
print("  2) 新建 session，Add Input -> Your Work -> 选中刚保存的 Output")
print("  3) 配置区设 MODE=\"resume\"（没跑完）或 MODE=\"extend\"（要更多轮），填 PREV_OUTPUT_SLUG")
'''))

# --------------------------------------------------------------------------- #
# 12. 续训工作流说明
# --------------------------------------------------------------------------- #
cells.append(md(r"""
## 四、多 session 续训工作流

Kaggle 单次 session 上限 12 小时，5.6 万张图 / 150 轮在 T4 上跑不完，必须分次。

```
session 1: MODE="fresh",  EPOCHS=60
   ↓ 跑完或被 11h 守护停掉 → Save Version
session 2: 挂载 session 1 的 Output → MODE="resume",  EPOCHS 不变
   ↓ 接着把剩下的轮数跑完（resume 会沿用上次的 total epochs）
session 3: 若已跑满 60 轮仍想继续 → MODE="extend", EXTEND_EPOCHS=150
```

- **`resume`**：沿用 `last.pt` 里记录的全部训练状态（优化器、EMA、数据顺序、
  总轮数），用于"没跑完接着跑"。**不会**增加总轮数。
- **`extend`**：`--route C --pretrained best.pt`，开一段新的训练，总轮数由
  `EXTEND_EPOCHS` 决定。注意这会重置优化器状态，学习率按新 schedule 走。
- 两种模式都要求 `PREV_OUTPUT_SLUG` 指向**上一版 Output**，并且 `RUN_NAME` 保持一致。

### 怎么定 `EPOCHS`

不要凭感觉填。先跑一次让它至少完成 1 个 epoch，从日志里读单轮耗时，
再用 `11h ÷ 单轮耗时` 反推本 session 能跑多少轮，然后把 `EPOCHS` 设成略小于这个数。
`EPOCHS` 只是**本次 session 的上限**，总轮数靠多次 `resume` 累加。

### 为什么 `RUN_NAME` 不能变

`resume` 依赖 ultralytics 的 `get_latest_run()`：它在工作目录下递归找最新的
`last*.pt`。`RUN_NAME` 变了就找不到，或者找错到别的实验上（第 7 个 cell 会清理
其它 `last*.pt` 来防这个）。
"""))

# --------------------------------------------------------------------------- #
# 13. FAQ
# --------------------------------------------------------------------------- #
cells.append(md(r"""
## 五、常见问题

**CUDA out of memory**
把 `BATCH` 手动设为 8（甚至 4）。双路骨干 + 三个检测头比单模态更吃显存，
T4 15 GB 上 `batch=16` 是舒适值，`imgsz` 不要降（目标中位仅 37 px，降分辨率伤精度）。

**Output 超 20 GB / 磁盘写满**
`/kaggle/temp` 不占 Output 配额，模板默认把数据、代码、日志都放那里。
若 Output 里出现 `code/`，说明 `/kaggle/temp` 不可写，退回了 `/kaggle/working`——
这种情况请把 `EPOCHS` 调小，并删掉不需要的检查点。

**训练日志里没有 `IR labels:` / `dual_labels_configured=False`**
双标签没生效，IR 头在裸奔。检查两点：`data.yaml` 副本的 `labels` 映射（第 6 个 cell
会断言），以及是否真的传了 `--config dual-fusion`。

**`--label-from keep` 与 `dual` 怎么选**
模板用 `keep`：映射已由第 5 个 cell 写好，且 Kaggle 上 `data.yaml` 在
`/kaggle/temp`（可写），让脚本再改写一次是多余的。若你想让脚本接管，
把 `dual` 传进去即可，但要确认它改写的是 `CFG_YAML`（已通过 `--data` 指向）。

**`resume` 时哪些参数能改**
resume 会用 `last.pt` 里记录的参数重建训练（`self.args = get_cfg(ckpt_args)`），
只有 `imgsz / batch / device / close_mosaic` 允许被本次命令行覆盖。
所以换卡后想降 `batch` 是有效的；改 `workers`、`--mm-dfs-weight`、`--epochs` 则不生效
（一律沿用上次的值）。要改这些，得用 `extend` 另起一段训练。

**训练启动后长时间停在扫描数据集**
数据层要遍历 22 万个文件建立索引，Kaggle 盘上首次扫描需要几分钟，属正常现象。
索引建好后每个 epoch 的取数会快很多。

**12 小时到点被硬杀**
`MAX_HOURS=11` 的守护会在硬杀前主动 `terminate`，`last.pt` 每个 epoch 都会更新，
所以最多丢一个 epoch。若连日志都没留下，说明 session 是异常终止，
下个 session 用 `MODE="resume"` 即可。

**要不要用 `device="0,1"` 吃两张 T4**
不建议。双路骨干 + 自定义融合模块走 `DataParallel` 容易踩到自定义 forward 的坑，
收益也不稳定。单卡 `device=0` 更省心。

**换 GPU 型号后速度变化**
P100 无 fp16 加速（`amp` 效果有限），T4 有；L4 / RTX 6000 更快但配额消耗不同。
换卡后 `BATCH` 会自动重算（`BATCH=None` 时），`RUN_NAME` 建议加后缀区分，
否则不同硬件的曲线会混在一个目录里。
"""))

# --------------------------------------------------------------------------- #
# 写出
# --------------------------------------------------------------------------- #
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

# 生成前自校验：每个 code cell 必须是合法 Python（只看语法，不解析变量）
import ast

for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    try:
        ast.parse(src)
    except SyntaxError as e:
        raise SystemExit(f"[错误] 第 {i} 个 cell 语法不合法：{e}")

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
n_md = sum(1 for c in cells if c["cell_type"] == "markdown")
n_code = len(cells) - n_md
print(f"已生成 {OUT}")
print(f"  markdown cell: {n_md}   code cell: {n_code}（语法校验通过）")