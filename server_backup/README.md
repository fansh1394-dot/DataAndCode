# server_backup

服务器 `/root` 下各项目的代码与实验记录备份（**不含数据集**）。生成于 2026-11-28。

## 内容

| 路径 | 来源 |
|---|---|
| `rivermind-data/Small-Object Detection/` | 小目标跨光谱对应性研究：脚本、配置、结果、上游代码 |
| `rivermind-data/MS2Fusion_reproduction/` | MS2Fusion 复现：源码、扩展、实验记录、分析、日志 |
| `rivermind-data/MutilModel_3485988898/` | 双光谱无人机检测主线：顶层脚本、docs/scripts/tools、ultralytics 改造 |

另有本仓库原有的 `code/`、`experiments/`、`results/`（DataAndCode 项目的完整工程与训练结果）。

## 过滤规则

- 排除数据集目录：`data/`、`data_clean/`、`images*/`、`labels*/`、`datasets/` 等
- 排除压缩包：`*.zip`、`*.rar`、`*.7z`
- 权重只保留 `best.pt` / `last.pt`，过程权重 `epoch*.pt` 全部排除
- 排除第三方运行时：`cuda121/`、`deps/`、`venv/`、`__pycache__/`
- 单文件 >95MB 不传（GitHub 单文件上限 100MB）

## 完整数据位置

原始数据仍在服务器：`/root/rivermind-fs/`、`/root/rivermind-data/`。
