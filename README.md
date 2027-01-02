# RoboMaster 装甲板视觉识别

本项目从视频中检测红蓝装甲板，识别 **1、3、4、7** 四种数字，并为需要姿态估计的应用提供四角点或十个关键点。仓库涵盖数据复核、训练、模型导出、视频推理和性能评测。共提供 **22 个推理包**，部分包共享权重，区别在推理框架、精度和后处理方式。

**[按系统下载](reports/platforms.md) · [安装说明](portability/README.md) · [实验报告与对比结果](experiments/README.md) · [训练与导出](docs/guide.md)**

## 22 个模型运行包对比

**第一次使用**可先试 V2.2 S。只要红蓝框选 Armor-P2，重视远处读号选 V3.2，需要连续姿态可试 K10-Lite-ESEKF。点击模型名查看实测依据，最后一列直接下载 Windows x64 或 Ubuntu 22.04 x64 运行包。

**联合**表示定位、颜色和数字都正确的目标占全部参考目标的比例，漏检计失败。**召回**只看检出，P2 无数字输出。**一致**表示预测与片源颜色、数字相符的比例，不计漏检。请只在相同指标、样本和硬件下比较。

| 模型与实测配置 | 识别表现 | 速度（FPS） | 优势 | 局限 | 适用场景 | 下载 ZIP |
|---|---:|---:|---|---|---|---|
| [ArmorFCN-V2.2-S](experiments/performance.md) | 联合 92.95% | 107.66 CPU | 比 Lite 多命中 12 个目标 | P95 为 13.47 ms | CPU 实时读号 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-S-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-S-Ubuntu-22.04-x64.zip) |
| [ArmorFCN-V2.2-Lite](experiments/performance.md) | 联合 89.82% | 113.82 CPU | CPU 均速高于 S | 召回率低于 S | 轻量四角点检测 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-Lite-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-Lite-Ubuntu-22.04-x64.zip) |
| [ArmorFCN-V3.2](experiments/performance.md) | 联合 93.47% | 39.63 CPU | 比 S 多命中 2 个目标 | CPU 耗时较高 | 远处小数字 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.2-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.2-Ubuntu-22.04-x64.zip) |
| [ArmorFCN-V3.1](experiments/performance.md) | 联合 92.17% | 56.02 CPU | 保留高清灰度细节 | 依赖高清输入 | 读号与速度折中 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.1-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.1-Ubuntu-22.04-x64.zip) |
| [ArmorFCN-V3-B](experiments/performance.md) | 联合 89.03% | 51.05 CPU | 单图输出，独显实测 107.66 FPS | 联合命中低于 V3.1 | 独显吞吐优化 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3-B-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3-B-Ubuntu-22.04-x64.zip) |
| [ArmorFCN-V2.1](experiments/performance.md) | 联合 89.82% | 73.81 CPU | 利用连续帧信息 | 换视频需重置状态 | 排查跳号 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.1-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.1-Ubuntu-22.04-x64.zip) |
| [ArmorFCN-V2](experiments/performance.md) | 联合 89.82% | 72.86 CPU | 检测与分类可分开检查 | 联合命中低于 S | 复现训练基线 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2-Ubuntu-22.04-x64.zip) |
| [ArmorVision](experiments/performance.md) | 联合 96.08% | 13.47 CPU | 检测召回率 97.65% | CPU 较慢，样本有重叠 | 离线检测框与读号 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorVision-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorVision-Ubuntu-22.04-x64.zip) |
| [Armor-P2](experiments/performance.md) | 召回 97.65% | 7.55 CPU | 只需输出框和颜色 | 无数字和角点 | 红蓝目标筛查 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Armor-P2-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Armor-P2-Ubuntu-22.04-x64.zip) |
| [Dual-V1](experiments/performance.md) | 联合 89.56% | 27.6 CPU | 可独立替换分类器 | 依赖透视矫正 | 四角与分类基线 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V1-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V1-Ubuntu-22.04-x64.zip) |
| [Dual-V2](experiments/performance.md) | 联合 89.82% | 26.79 CPU | 检测召回略高于 V1 | 本轮有颜色误判 | 光照增强对照 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V2-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V2-Ubuntu-22.04-x64.zip) |
| [Dual-V3](experiments/performance.md) | 联合 91.91% | 27.26 CPU | Dual 三版中联合命中最高 | CPU P95 为 44.41 ms | 优先保留四角检出 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V3-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V3-Ubuntu-22.04-x64.zip) |
| [K10-ONNX](experiments/performance.md) | 联合 90.6% | 21.24 CPU | 单图集成十点与 PnP | 依赖相机参数 | ONNX 位姿集成 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-ONNX-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-ONNX-Ubuntu-22.04-x64.zip) |
| [Fast10 v2 · V32](reports/fast10-v2.md) | 联合 92.12% | 150.08 CPU | P95 为 8.41 ms | 需 AVX2，仍有超时 | 低延迟读号 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Ubuntu-22.04-x64.zip) |
| [V22-Lite-OpenVINO](ArmorFCN/liteov/评测报告.md) | 联合 91.90% | 133.72 CPU | 原生 FP32 接口 | P95 为 11.69 ms | C++ 视频链路 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/V22-Lite-OpenVINO-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/V22-Lite-OpenVINO-Ubuntu-22.04-x64.zip) |
| [Lite120 · hybrid](ArmorFCN/lite120/评测报告.md) | 联合 91.93% | 261.68 CPU | 混合精度降低 CPU 占用 | 120 Hz 下仍有错过期限的帧 | 高帧率采集 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Lite120-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Lite120-Ubuntu-22.04-x64.zip) |
| [K10-OpenVINO · split](reports/intel.md) | 一致 99.31% | 23.38 核显 | 可分段执行 | 首次编译耗时 | OpenVINO 集成 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-OpenVINO-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-OpenVINO-Ubuntu-22.04-x64.zip) |
| [K10-Lite · edge](reports/lite.md) | 一致 99.89% | 177.57–192.33 核显 | 细化灯条边缘 | 单帧姿态有双解 | 快速十点定位 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-Ubuntu-22.04-x64.zip) |
| [K10-Lite-ESEKF](reports/esekf.md) | 一致 99.90% | 174.74–180.93 核显 | 抑制姿态翻转 | 可能有跟踪滞后 | 连续视频姿态 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-ESEKF-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-ESEKF-Ubuntu-22.04-x64.zip) |
| [K10-V4](reports/v4.md) | 一致 93.88% | 225.79 核显 | 比 Lite 多命中复核目标 | 额外预测也增加 | 十点定位基线 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V4-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V4-Ubuntu-22.04-x64.zip) |
| [K10-V4.1](reports/v42.md) | 一致 96.82% | 313.67 核显 | 可见点中位误差降至 0.94 px | 仍有侧视漏检 | 精细角点定位 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V41-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V41-Ubuntu-22.04-x64.zip) |
| [K10-V4.2](reports/v42.md) | 一致 96.10% | 290.56 核显 | 远处侧视补检更多 | 补检会引入误报 | 远距小目标 | [Win](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V42-Windows-x64.zip) · [Ubuntu](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V42-Ubuntu-22.04-x64.zip) |

### 如何比较这些数字

- **前 13 项**使用同一批 256 帧、383 个自动参考目标，速度为 i9-14900HX 的 CPU 单帧串行均速。ArmorVision 的 8 段视频中有 6 段曾用于训练或验证。[CPU 与独显详细对照](experiments/performance.md)
- **Fast10 v2 和两款原生 Lite** 各测 18,664 帧。Fast10 取本机开发版 V32 优化配置，以 1,000 ÷ 6.663 ms 换算 FPS。Lite120 用模拟 1440×1080 输入，列出纯计算能力，120 Hz 调度下实际输出 119.94 Hz。[十种 Fast10 配置](experiments/latency.md)
- **最后六项**为历史 Intel 核显配合 CPU 的测试，下载列提供跨平台 CPU 包，速度需在目标设备复测。OpenVINO、Lite 和 ESEKF 的识别统计均取 2 米蓝 4。前两项使用 522 帧，ESEKF 在 3,128 帧的 5,244 个预测中有 5,239 个相符，速度取 522 帧单请求测试。
- **V4、V4.1、V4.2** 使用 5 米红 7 和蓝 4。V4 取同色同号统计，后两版取时序一致率及异步吞吐。V4.2 的相符预测从 1,645 增至 1,800，总预测也从 1,699 增至 1,873，所以一致率略降。姿态精度需单独评估。[十点与姿态实验](experiments/geometry.md)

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
