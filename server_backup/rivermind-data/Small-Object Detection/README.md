# 拥挤小目标跨模态对应实验

## 已部署的首轮基线

项目路径为 `/root/rivermind-data/Small-Object Detection`。`upstream/sources.json` 记录 6 个 GitHub 仓库的来源、固定提交和下载包 SHA-256。首轮统一用 YOLOv11-RGBT 公开代码。

- RGB、热红外、固定双流分别训练。统一用 YOLO11n、640 输入、150 个 epoch、batch 16 和 seed 27，从头训练，保持几何增强与颜色增强一致。双流采用作者公开的双分支中层拼接，输入为 RGB 和单通道热红外。
- 预测级融合复用两个单模态模型。每路分数仅在各自验证集上做单调逻辑校准，随后以固定 0.55 IoU 做同类去重。热红外分支另报原生热红外标注成绩。四组共同比较使用 RGB 参考框。
- 另安排无训练局部对齐对照。在热红外预测附近对两路图像梯度做局部相位相关，再用同一套预测级融合。窗口为 128 px，响应下限 0.15，位移上限 16 px。已用已知平移验证位移方向，真实图像的收益等待模型结果。
- DroneVehicle 保留 OBB 多边形格式。图像裁去原包四周 100 px 白边，越界框与有效区域相交后重新拟合旋转框。原始水平框以四点表示，未知类别、无框和退化实例的统计保存在 `data/dronevehicle/audit.json`。
- KAIST 在官方 trainval 中按五个完整序列留出验证，得到 6,857 对训练和 2,035 对验证，官方 2,252 对测试保持原切分。各模态采用各自的框，读取遵循 AR-CNN 的类别和重遮挡过滤。MR−2 由下载的 MS-DETR 评测实现按官方测试帧编号计算。
- 产物为原始检测预测、校准后的融合预测、AP50、AP75、AP50–95、AP_small、AR_small、KAIST MR−2 和实例身份诊断。DroneVehicle 的 AP 使用多边形 IoU。

## 对应歧义分析

`results/gt-correspondence/` 有已运行的逐实例检查及分组汇总。KAIST 验证集和测试集使用双模态原版框，在固定框尺寸、归一化偏移分组内比较有近邻和无近邻。测试集纳入 2,777 个有可比较邻居的真值实例，最近中心匹配有 4 例错误。M3FD 使用已知横向平移与共同视野，4 px 人工平移对应 2,009／29,190 个错配。两项数字来自真值框几何对照。

`evaluate_baselines.py` 在 KAIST 两路预测产生后按各自标注关联目标身份，输出最近邻正确配对、误接邻居、身份待定，以及两路均检出的真值实例数。对 DroneVehicle 的同类配对诊断需先抽查和确认一批跨谱实例身份。接下来的方法验证沿用当前测试划分和预测输出，尽量在发现重复失败现象后再训练新融合模块。

## 已下载的局部对齐和强方法参考

- AR-CNN 是 KAIST 的局部对齐对照，仓库发布了推理、配对标注读取与偏移评测代码。作者实现依赖旧版 PyTorch 和编译算子，发布权重与旧运行环境需独立确认。 [AR-CNN](https://github.com/luzhang16/AR-CNN)
- UA-CMDet 是 DroneVehicle 的候选学习式对照，作者代码使用旧版 MMDetection 和自定义算子。FressDet 提供更近的旋转框学习基线，作者公开运行配置的主表结果使用 DrMOD，后续需要按本文数据协议重新评测。 [UA-CMDet](https://github.com/SunYM2020/UA-CMDet) · [FressDet](https://github.com/Riiluo/FressDet)
- TSFADet 作者仓库只有论文展示材料，尚未发布训练实现。 [TSFADet](https://github.com/yuanmaoxun/TSFADet)

## 运行状态与产物

`run_baselines.sh` 是已经部署的单卡队列，状态文件为 `baseline-status.tsv`。队列先执行 KAIST 的三组训练和检测评估，再执行 DroneVehicle。GPU 释放后自动启动。每组训练日志在 `logs/`，权重在 `runs/`，预测和指标在 `results/`。双流水平框和双流旋转框均已在 CPU 用真实数据完成一轮训练和评测检查。正式训练结果随队列产生。
