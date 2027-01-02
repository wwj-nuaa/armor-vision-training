# RoboMaster 装甲板视觉识别

本项目从视频中检测红蓝装甲板，识别 **1、3、4、7** 四种数字，并为需要姿态估计的应用提供四角点或十个关键点。仓库涵盖数据复核、训练、模型导出、视频推理和性能评测。共提供 **22 个推理包**，部分包共享权重，区别在推理框架、精度和后处理方式。

**[按系统下载](reports/platforms.md) · [安装说明](portability/README.md) · [实验报告与对比结果](experiments/README.md) · [训练与导出](docs/guide.md)**

## 先按输出选模型

| 需求 | 建议起点 | 取舍 |
|---|---|---|
| 只要位置和红蓝颜色 | [Armor-P2](装甲板模型/README.md) | 输出检测框，无数字与姿态 |
| 检测框和数字 | [ArmorVision](armor_vision/README.md) | 两阶段便于排查误差，CPU 耗时较高 |
| 普通 CPU 同时读角点和数字 | [ArmorFCN V2.2](ArmorFCN/v22/README.md) | Lite 更快，S 在同帧测试中漏检更少 |
| 优先辨认小数字 | [ArmorFCN V3.2](ArmorFCN/v32/README.md) | 数字分支更准，耗时高于 V2.2 |
| 分开训练定位和分类 | [Dual V1–V3](dual/README.md) | 可单独替换分类器，依赖角点和透视矫正质量 |
| 十点定位与位姿 | [K10 Lite](dual/k10_trial/lite/README.md) 或 [V4.2](dual/K10_V42/README.md) | Lite 偏速度，V4.2 重点改善远距离侧视。换相机后须校准 |
| 在同一接口下比较 CPU 优化 | [Fast10 v2](reports/fast10-v2.md) | 支持十种配置，需 AVX2，延迟受硬件和负载影响 |

## 跑通第一个视频

1. 下载对应系统的 **ArmorFCN-V2.2-Lite** ZIP，支持 Windows x64 和 Ubuntu 22.04 x64。解压到独立目录，保留子目录。
2. 按[运行指南](portability/README.md)准备 Python 3.11 虚拟环境。在解压目录中用该环境的 Python 执行以下命令，将 input.mp4 换成自备的 3840×2160 视频。
3. 打开新生成的 result.jsonl，每行对应一帧。不同模型的坐标系和字段见各包说明。

~~~shell
python -m pip install -r requirements.txt
python run_model.py input.mp4 result.jsonl
~~~

## 项目目录

| 位置 | 内容 |
|---|---|
| [ArmorFCN](ArmorFCN/README.md) · [dual](dual/README.md) | 版本说明、模型结构、训练和推理入口 |
| [armor_vision](armor_vision/README.md) · [装甲板模型](装甲板模型/README.md) | 两阶段识别和 P2 检测 |
| [experiments](experiments/README.md) | 实验结论、可用表格软件打开的对比数据、原始报告索引 |
| [reports](reports/README.md) · [portability](portability/README.md) | 发布测试记录、校验清单、系统适配和打包 |
| [evaluation](evaluation/README.md) · DataQualityAudit | 本地同帧评测、角点复核、数据质量与划分检查 |
| local/logs、local/notes | 本地运行日志和实验方案 |

## 数据和适用范围

本地素材覆盖 15 mm 约 5 米平视、24 mm 约 2 米俯拍、24 mm 约 3 米平视。三个以焦距开头的目录保留原始视频。训练图片、标注、视频及逐帧缓存仅保存在本地。公开下载请使用 Release 中带系统后缀的 ZIP。

功能测试检查能否正常推理，准确率和速度需查看对应实验。自动参考框可能漏标，历史视频与部分模型训练集有重叠。更换相机或场地后，应使用独立标注重新评估。
