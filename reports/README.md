# 装甲板视觉模型功能测试

[实验报告与对比数据](../experiments/README.md)

**[Fast10 v2 下载与测试报告](fast10-v2.md)** · [Windows](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Windows-x64.zip) · [Ubuntu 22.04](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Ubuntu-22.04-x64.zip)。本次更新 8 种 CPU 推理配置，原版下载仍保留。

[跨平台下载与逐配置测试](platforms.md) · [Windows 和 Ubuntu 使用说明](../portability/README.md)

| 测试范围 | 结果与边界 | 入口 |
|---|---|---|
| 基础版 12 包 | 匿名下载、完整性校验、独立解压和 Windows CPU 推理。双模型核对视频标记，未逐项核对文字 | [逐包结果](original.md) · [下载](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/models-v1) |
| 扩展版 10 包 | 32 种运行配置均输出 32 帧。Fast10 的 Dual1 和 Dual1 P95 各有 1 帧未找到颜色和号码均相符的目标 | [逐配置结果](extended.md) · [下载](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/models-v2) |
| 训练归档 2 包 | 校验文件结构和哈希。初始权重、中间轮次及独立训练分支不作整机推理结论 | [权重索引](weights.md) · [校验清单](SHA256SUMS.txt) |

两批功能抽测均使用 3 米平视短片。每帧可能出现多个目标，至少一个匹配不能说明其余目标都正确。选择模型时还应查看下方包含漏检、误检和耗时的历史报告。测试用视频、训练图像及标注未上传。

## 历史实测

[ArmorFCN 共同帧对比](history/ArmorFCN_CPU共同帧对比报告.md) · [本地复核步骤](../evaluation/README.md)

| 对比项目 | 数据及用途 |
|---|---|
| [15 款 CPU 同帧测试](cpu.md) · [CPU 与 GPU 对照](gpu.md) | 8 段视频、256 帧、383 个自动参考目标。ArmorVision 与部分素材存在训练或验证重叠，不能据此推断泛化排名 |
| [Fast10 全量对照](fast10.md) | 查看相同画面上 CPU、独显加速与基线的一致性和延迟分布。发布的 Fast10 包采用 CPU 路径 |
| [K10 核显](intel.md) · [K10 Lite](lite.md) · [ESEKF](esekf.md) | 区分整图与分段吞吐、单帧几何解与连续姿态稳定性 |
| [Lite 与 V4](v4.md) · [V4 与 V4.1](v41.md) · [V4.1 与 V4.2](v42.md) | 对照标注点、远距离数字与窄侧视表现。姿态和距离使用估计参数，部署前需重新标定 |

## 扩展下载

| ZIP 直接下载 | 用途 |
|---|---|
| [ArmorVision](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/ArmorVision.zip) | 检测、颜色与数字识别，CPU 或 CUDA |
| [Armor-P2](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/Armor-P2.zip) | 红蓝装甲板框检测，不读数字 |
| [Fast10](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/Fast10.zip) | Windows x64 CPU 加速，10 种配置和 8 种 P95 配置 |
| [K10-ONNX](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-ONNX.zip) | 十点定位与单帧姿态，CPU |
| [K10-OpenVINO](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-OpenVINO.zip) | Intel 核显整图与分段推理 |
| [K10-Lite](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-Lite.zip) | 轻量十点模型，含基础与增强版 |
| [K10-Lite-ESEKF](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-Lite-ESEKF.zip) | 连续视频姿态滤波 |
| [K10-V4](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-V4.zip) | 十点定位、跟踪与姿态 |
| [K10-V41](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-V41.zip) | V4.1 边缘拟合与十点修正 |
| [K10-V42](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-V42.zip) | V4.2 窄侧视补检和小目标识别 |

[K10 训练权重](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-Checkpoints.zip) · [中间检查点与初始权重](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/Training-Extras.zip) · [SHA-256 清单](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/SHA256SUMS.txt)
