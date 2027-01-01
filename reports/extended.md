# 扩展模型逐包功能测试

[返回测试目录](README.md) · [扩展下载页](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/models-v2)

本次在 Windows x64、i9-14900HX 和 Intel 核显上，使用各运行包的脚本与权重。ArmorVision 和 P2 选 CPU，采用 Ultralytics 8.4.178。K10-ONNX 用 CPU，其余 K10 路径调用 OpenVINO 2026.5.1 核显。Fast10 用 CPU。

测试片来自约 3 米平视 4K 视频。红蓝两方各取 1、3、4、7 号，在每段 40% 位置起连续取 4 帧，共 32 帧。沿用同一段短片检查各配置，逐行解析结果。帧内只要有一个预测与目录颜色和号码相符即计一次，P2 只比颜色。未做位置匹配，多余预测不会扣分。不同目标片段直接拼接，不能据此评价长期跟踪或多车交会。以下数字只用于验证功能，不能等同于检测准确率或召回率。

K10 坐标在 1620×690 区域内，映射到原始 4K 的公式为 (2x+300, 2y+680)。请用实际内参和安装角重新校准，姿态有效性与精度未在本次短片中验证。历史数字详见[原始评测索引](README.md)。

## Armor-P2

[只检测位置与红蓝颜色](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/Armor-P2.zip) · 用 predict.py 对同一视频分别加载 armor.onnx 和 best.pt。命中列只检查颜色。该版本没有数字分类头。历史 CPU 样本中，383 个参考目标有 374 个定位和颜色匹配。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| ONNX | 32/32 | 56 | 32/32 |
| PT | 32/32 | 56 | 32/32 |

## ArmorVision

[YOLO 检测与 ResNet18 数字分类](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/ArmorVision.zip) · 使用 --device cpu --fps 60 --no-annotated。默认视频抽样频率为 3 FPS。历史 CPU 联合命中 368/383，8 段中有 6 段曾用于训练或验证，跨模型比较存在偏差。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| CPU | 32/32 | 54 | 32/32 |

## Fast10

[Windows x64 CPU 加速，10 种模型配置](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/Fast10.zip) · 需要 AVX2、VC++ 运行库和 OpenVINO。P95 行表示启用 --p95 的拆分实现，不代表耗时百分位值。每个目标输出颜色、四角点和数字，原图坐标需加 (300, 680)。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| Dual1 | 32/32 | 48 | 31/32 |
| Dual2 | 32/32 | 48 | 32/32 |
| Dual3 | 32/32 | 48 | 32/32 |
| V2ORT | 32/32 | 47 | 32/32 |
| V21 | 32/32 | 47 | 32/32 |
| V3B | 32/32 | 47 | 32/32 |
| V31 | 32/32 | 47 | 32/32 |
| V32 | 32/32 | 47 | 32/32 |
| S | 32/32 | 48 | 32/32 |
| Lite | 32/32 | 48 | 32/32 |
| Dual1 P95 | 32/32 | 48 | 31/32 |
| Dual2 P95 | 32/32 | 48 | 32/32 |
| Dual3 P95 | 32/32 | 48 | 32/32 |
| V2ORT P95 | 32/32 | 47 | 32/32 |
| V21 P95 | 32/32 | 47 | 32/32 |
| V3B P95 | 32/32 | 47 | 32/32 |
| V31 P95 | 32/32 | 47 | 32/32 |
| V32 P95 | 32/32 | 47 | 32/32 |

## K10-ONNX

[单图十点检测、识别和姿态解算](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-ONNX.zip) · ONNX Runtime CPU。输入按 4K 裁剪并缩放到 1620×690。只读取分数高于 0.28 的行，使用姿态前检查有效性。单帧解算可能出现平面双解。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| 默认 | 32/32 | 45 | 32/32 |

## K10-OpenVINO

[核显整图或分段推理](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-OpenVINO.zip) · gpu 使用整图，split 使用核显前段和 CPU 后段。combined 初始化两种设备。本次 video_cli.py 逐帧调用 one，未验证双设备并发吞吐。按 digit_probs 最大项映射为 1、3、4、7。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| gpu | 32/32 | 45 | 32/32 |
| split | 32/32 | 45 | 32/32 |
| combined | 32/32 | 45 | 32/32 |

## K10-Lite

[轻量十点检测与边缘拟合](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-Lite.zip) · fast、edge 和 pure 使用 run_video.py。另用 aug_runtime.Lite 分别加载基础和增强权重，见下方分辨率测试。Pure 使用集成 PnP 模型。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| fast 480 | 32/32 | 45 | 32/32 |
| edge 480 | 32/32 | 45 | 32/32 |
| pure | 32/32 | 46 | 32/32 |

以下补充检查仅统计非空帧和候选数。

| 检测器与宽度 | 有输出的帧 | 候选总数 |
|---|---:|---:|
| lite 416 | 32/32 | 44 |
| lite 480 | 32/32 | 46 |
| lite 576 | 32/32 | 46 |
| lite 640 | 32/32 | 46 |
| aug 416 | 32/32 | 45 |
| aug 480 | 32/32 | 45 |
| aug 576 | 32/32 | 47 |
| aug 640 | 32/32 | 46 |

## K10-Lite-ESEKF

[连续视频姿态滤波](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-Lite-ESEKF.zip) · 历史测试在 2 米蓝 4 的 3,128 帧中记录到 5,244 个板实例。相邻旋转变化超过 30° 的次数从 357 降至 0。平滑度改善不等于绝对角度正确。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| 默认 | 32/32 | 45 | 32/32 |

## K10-V4

[十点定位、数字识别、轨迹和姿态](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-V4.zip) · 默认使用 480×208。另测 576 宽检测器及独立 PnP 图。独立图没有跨帧状态。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| 默认 | 32/32 | 47 | 32/32 |

以下补充检查仅统计非空帧和候选数。

| 检测器与宽度 | 有输出的帧 | 候选总数 |
|---|---:|---:|
| V4 576 | 32/32 | 48 |
| V4 PnP | 32/32 | 47 |

## K10-V41

[V4.1 边缘拟合与十点残差修正](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-V41.zip) · 历史人工复核 89 张图，V4 和 V4.1 都检出 142/143，匹配后颜色和数字均正确的数量分别为 142 和 141。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| 默认 | 32/32 | 47 | 32/32 |

## K10-V42

[V4.2 远距离红方小目标识别与补检](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v2/K10-V42.zip) · 历史 5 米红 7 窄侧视共同预测中，时序数字正确从 V4.1 的 115/145 提升至 141/145。开发时查看过测试片，该结果只说明原场景回归表现。补检可能引入同色误检。

| 配置 | 有输出的帧 | 检测框总数 | 有相符目标的帧 |
|---|---:|---:|---:|
| 默认 | 32/32 | 47 | 32/32 |
