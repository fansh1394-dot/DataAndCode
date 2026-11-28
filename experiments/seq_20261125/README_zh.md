# 新协议实验执行记录

启动日期：2026-11-25。授权：用户确认按上一轮评估给出的执行序列开始实验。

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Verification Status: RUNNING；数据划分、数值自检和真实数据接口检查已通过，训练结论尚未产生。
- Version Label: seq_20261125_v1

## 固定协议

新数据根：`/root/rivermind-fs/mendeley_seq_v1`。训练/验证/测试4235/811/788帧，分别34/8/9个序列；序列、完全相同RGB图和完全相同IR图均不跨集。图像只建立链接；标签复制为新版本，原始数据未改。划分仅根据帧数、尺寸桶和背景数量选择，不使用模型预测或AP。完整帧来源及四类文件SHA256保存在数据根`manifest.json`。

划分哈希：`5410906eb7adfab29a8894db6a73e74946fe5858b17186f083d392b01c78f56e`。

训练统一YOLO26 concat、640、batch16、FP32、150轮上限、patience30、workers4；`route A`随机初始化，在构建模型之前设置种子。主对照没有加载旧划分上的项目权重。各实验输出名称唯一，保存断点；重启队列会根据成功标记跳过完成阶段，并对有优化器状态的中断实验使用`--resume`。

所有实验实现位于独立实验目录，未改动原始YOLO26源码。AsyncMild使用p0.25、x/y各±1–2px、旋转±0.5°；IR图像及IR标签共同变换，RGB图像/标签不变，填充值114。旧Async未同步IR独立标签，新实验不沿用这一行为。

## 已启动队列

服务器实验根：`/3250410011/root/rivermind-fs/DataAndCode/experiments/seq_20261125`。

1. `M0_seq_b16_s0`：已经启动，固定新协议基线。
2. `AsyncMild_seq_b16_s0`：等待M0完成后自动训练。
3. 两模型验证集clean、±x/±y的2/4/6/8px、±1/±2°旋转，共各21种条件。
4. 新M0固定train128帧的正样本/STAL/P3–P5诊断，以及val640/800的尺度AP对照。
5. 条件触发`ScaleAssignV2_seq_b16_s0`和`SelectiveDistillV2_seq_b16_s0`；只有两单项都过线才跑`JointV2_seq_b16_s0`。
6. M0补s1/s2；只有验证集过线候选才补s1/s2。用验证集序列为单位做400次配对bootstrap，报告条件于三个种子的CI，不把逐帧样本数当成独立重复。
7. 根据三种子验证结果冻结finalists，再对新test评测并汇总。

筛选线固定在`protocol.json`和`decide.py`，不会根据test改变。尺度AP采用COCO的完整GT/预测匹配及桶外ignore规则；原Ultralytics主AP与COCO尺度AP分别标明，不能混用绝对数值。固定conf0.25召回、定位误差、FP、rho×尺度分桶同时保存。

ScaleAssignV2仅对融合两个坐标头的<16px候选排序用GeoShape，软目标质量使用真实IoU，其余尺度和单模态头维持M0；不扩GT回归框。SelectiveDistillV2仅在冻结新M0的800输入相对640验证AP<16提高至少1pp且整体提高时启动；训练中用冻结教师的IoU≥0.5且conf≥0.25目标匹配筛选P3目标邻域，10轮warmup，前景特征迁移权重0.5，背景权重0，教师分2帧microbatch执行。两者均不引入推理算子。

## 自检证据

数据与数值检查已通过：序列及双模态精确重复跨集为0；增强时RGB不动、IR图像与标签移动一致；大目标分配数值保持原实现；tiny质量分数仍为真实IoU；COCO尺度ignore保留正确大目标预测；蒸馏梯度仅在可靠前景邻域。另用真实YOLO26四头完成了候选损失的CPU前向/反向和checkpoint序列化检查；用新train的4帧验证了新增评测和分配诊断接口。4帧检查只用于接口验证，不作为正式科学结果，临时预测与文件已清理。

## 2026-11-25 续训记录

M0 seed0已完成150轮。首次AsyncMild启动在首个batch暴露框架边界错误：随机翻转IR标签实例时，项目通用`Instances.fliplr`无条件索引`segments`，而本数据是bbox-only、`segments=None`，于是DataLoader worker抛`TypeError`。这是数据增强实现错误，不是断网导致的模型崩溃；Async该次未写出任何epoch checkpoint，不存在可续的训练权重。

修复仅位于`seq_data_contract.py`实验私有入口：对bbox-only实例翻转bbox；只有segments/keypoints存在时才变换对应数据。原M0和原始项目源码均未改动。重跑前要求实际`RandomFlip` + Async变换烟测通过，之后队列跳过M0并重新启动AsyncMild s0。失败尝试的日志及returncode保留。

本次网络恢复时服务器没有活跃训练进程，M0的150轮CSV/权重完整；Async失败产物只有args/标签图、无checkpoint。翻转修复的真实增强烟测通过后，队列跳过已完成M0并重跑AsyncMild s0；新run已推进到epoch 3，checkpoint与GPU正常，未再出现该TypeError。

## 鸟机支线当前状态

`bird_tracks/manifest.json`已冻结真实AVID划分：82段/22902帧训练，20段/5888帧验证；官方Val13段/3250帧只作最终test，视频互不重叠。保留真实RGB/IR对，不生成灰度伪IR或合成other。没有独立IR框，也未核实帧率，暂不报告物理秒速度或每小时误警。

当前服务器没有找到旧`bdc3_*`或`M0BD_nc2/nc3`权重，T0–T3尚未开始；恢复可用、验证视频未参与其训练的鸟/机检测权重后，才能生成真实检测跟踪缓存。不能用本轮nc1 M0的单类分数代替鸟/机外观证据，也不能用GT轨迹替代端到端评测。该缺项不会阻塞本轮无人机检测主队列。

P4残差可靠性模块尚未加入主队列，待温和增强与定位诊断结果后再决定；ONNX/RKNN导出和物理开发板验证在最终方案冻结后进行，不把GPU结果或参数量换算成板端成绩。

## 运行与恢复

队列日志：`logs/queue.log`；逐实验日志：`logs/<实验名>.log`；当前阶段：`status/current.json`；观察心跳：`status/heartbeat.json`。后台进程脱离SSH，网络连接断开不会向其发送终端挂断信号；服务器实例被关闭或重建仍会中断，需要重新连接后恢复。

队列自带文件锁，避免重复训练。异常退出会记录返回码并停止后续派发；观察器只记录异常，不终止模型、不自动重试失败实验。续训时在工程环境设置`MM_PROJ`，从服务器实验根执行`pipeline.py`。此命令会接续已保存的阶段，不从头覆盖结果。

## 2026-11-26 实例关闭后的恢复

新SSH端口30411。`AsyncMild_seq_b16_s1`已完成44轮，`last.pt`内部epoch=43（从0计数），优化器、EMA及seed1/batch16/150轮配置完整，续训从显示第45轮继续。15份成功阶段记录的SHA256在重启前后完全一致，已完成的M0三种子、s0错位评测、尺度诊断与候选选择均跳过。

恢复时GPU显存占用约23GB，实际空闲不足1GB，故在私有队列入口增加资源等待：空闲显存≥21000MiB、利用率≤5%，连续3次检查通过后才派发GPU阶段；每15秒检查一次。等待期间`status/current.json`标为`waiting_gpu`且命令已含`--resume`。观察器把资源等待与训练输出停滞区分处理，不终止其他GPU任务，不更改原实验batch或学习率。

该阶段结束后继续s1验证、AsyncMild s2训练与验证、三种子确认、冻结finalists和test汇总；条件未通过的分配/蒸馏仍遵循此前已保存的选择结果。具体恢复证据记录在`status/recovery_20261126_30411.json`。
