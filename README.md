# 装甲板视觉模型训练与部署

**[Fast10 v2 下载与测试报告](reports/fast10-v2.md)** · [Windows](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Windows-x64.zip) · [Ubuntu 22.04](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Ubuntu-22.04-x64.zip)。本次更新 8 种 CPU 推理配置，原版下载仍保留。

**[按模型选择 Windows 或 Ubuntu 22.04 运行包](reports/platforms.md)** · [安装和使用说明](portability/README.md) · [跨平台 Release](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/platforms-v1)

新用户请从上方表格选择模型和系统。22 个模型均提供 x64 CPU 版，解压后按包内 README 安装 Python 3.11 依赖，用 `python run_model.py input.mp4 result.jsonl` 推理。K10 跨平台版无需 Intel 核显。下方基础版与扩展版保留原始接口、硬件要求和训练资料。

[功能测试与历史评测](reports/README.md) · [基础版下载](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/models-v1) · [扩展版下载](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/models-v2)

公开提供 **22 个推理包**。只需检测红蓝装甲板可选 Armor-P2，普通 CPU 读数字可从 ArmorFCN V2.2 Lite 开始。需要十点与姿态时可用 K10-ONNX，Intel 核显可试 K10 V4.2。数字分类仅支持 1、3、4、7。不同包可能共享权重。

## 扩展版 · 10 个推理包

解压后按包内「使用指南.md」运行。除 K10-ONNX 外，表中 K10 运行包需要 Intel 核显和对应驱动。Fast10 使用 Windows x64、AVX2 和 VC++ 运行库。[查看各配置实测结果](reports/extended.md)。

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

训练归档与推理包分开下载，文件用途见[扩展权重索引](reports/weights.md)。下方训练说明适用于基础版。

## [基础版 · 12 个独立推理包](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/models-v1)

以下 12 个版本均已通过 Windows CPU 推理抽测。无需登录 GitHub，按版本下载一个 ZIP，解压后阅读包内 README。Python 包附带 requirements.txt 和独立入口。下文的源码命令适用于完整仓库。

| 系列 | ZIP 直接下载 |
|---|---|
| ArmorFCN 基线 | [ArmorFCN-V2](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.zip) · [ArmorFCN-V2.1](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.1.zip) |
| ArmorFCN 轻量版 | [ArmorFCN-V2.2-Lite](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.2-Lite.zip) · [ArmorFCN-V2.2-S](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.2-S.zip) |
| ArmorFCN 联合模型 | [ArmorFCN-V3-B](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V3-B.zip) · [ArmorFCN-V3.1](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V3.1.zip) · [ArmorFCN-V3.2](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V3.2.zip) |
| YOLO 双模型 | [Dual-V1](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Dual-V1.zip) · [Dual-V2](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Dual-V2.zip) · [Dual-V3](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Dual-V3.zip) |
| Windows x64 原生包 | [Lite120-win64](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Lite120-win64.zip) · [V22-Lite-OpenVINO-win64](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/V22-Lite-OpenVINO-win64.zip) |

[SHA-256 校验清单](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/SHA256SUMS.txt)

## 先选模型

| 使用场景 | 建议起点 | 选择依据与限制 |
|---|---|---|
| 普通 CPU 跑视频 | [V2.2 Lite + Tiny](ArmorFCN/v22/评测报告.md) | 576×432 检测，48×48 灰度分类。同轮平均 10.059 ms，P95 为 14.786 ms |
| CPU 侧兼顾识别与检测 | V2.2 S + Tiny | 640×480 检测，同轮联合命中率 92.06%，Lite 为 91.93%。差距很小，建议用现场画面复测 |
| Windows C++ 部署 | [Lite OpenVINO](ArmorFCN/liteov/评测报告.md) 或 [Lite120](ArmorFCN/lite120/评测报告.md) | 前者为 FP32 基线，后者可选混合精度。120 Hz 来自模拟输入调度 |
| GPU 优先吞吐 | [V3-B](ArmorFCN/v3b/评测报告.md) | 单图联合输出，同轮平均 90.36 FPS。5 米蓝 4 数字准确率仅 80.827% |
| 远处小数字 | [V3.1](ArmorFCN/v31/评测报告.md) 或 [V3.2](ArmorFCN/v32/评测报告.md) | V3.1 采样高清灰度纹理。V3.2 加入红蓝通道差，5 米蓝 4 共同匹配目标中正确 1596/1606。同轮 GPU 平均从 62.36 降至 41.08 FPS |
| 排查跳号或复现实验 | [V2](ArmorFCN/完整视频评测.md) 与 [V2.1](ArmorFCN/v21/评测报告.md) | 共用检测和分类 ONNX，后者增加因果时序跟踪，适合隔离时序处理的影响 |
| 研究光照、数据增强和关键点训练 | [dual](dual/) | YOLO11n-Pose 定位，透视矫正后用 MobileNetV3-Small 分类。可独立替换检测器或分类器 |

这些结果来自历史实验。V2.2 在 i9-14900HX 上用 8 段 4K 视频共 18,664 帧对照，计时不含解码、截取、绘制和写盘。自动参考可能漏标。共同数字准确率仅覆盖各模型都匹配到的目标，联合命中率以全部参考目标为分母。不同批次的负载与线程配置有差异，详见 [CPU 共同帧对比](ArmorFCN_CPU共同帧对比报告.md)。每段视频只有一种号码，多车交会需单独验证。

## 用自己的视频试跑

在仓库根目录打开 PowerShell。建议使用 Python 3.11 或更新版本。先用 CPU 环境，使用自备视频。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy opencv-python scipy pillow onnxruntime
python ArmorFCN/v22/run22.py input.mp4 lite.jsonl
python ArmorFCN/v22/run22.py input.mp4 s.jsonl --model S
python ArmorFCN/run32.py input.mp4 v32.jsonl --device cpu
Get-Content lite.jsonl -First 1
~~~

将 input.mp4 换成实际路径，输出使用新文件名。原始素材为 3840×2160。上述入口按比例截取横向 300 至 3540、纵向 680 至 2060 的区域。目标落在区域外会漏检。换相机时先检查取景和裁剪，再调整模型。

JSONL 每行对应一帧，frame 从 0 起。detections 为空表示该帧没有输出。corners 为原图像素坐标，color 为 red 或 blue，digit 为号码，track_id 只在该视频内有效，digit_score 是轨迹上的数字证据占比。V3.2 默认单板模式。仅在相邻板同号且不同车辆不会靠得太近时尝试 --adjacent，并检查 assisted 和 independent_digit。

### 其他 ONNX 入口

~~~powershell
python ArmorFCN/run_ort.py input.mp4 v2.jsonl
python ArmorFCN/run_v21.py input.mp4 v21.jsonl
python ArmorFCN/run3b.py input.mp4 v3b.jsonl
python ArmorFCN/run31.py input.mp4 v31.jsonl
~~~

以上四个入口和 run32.py 可加 --device cuda。另建 GPU 环境，安装匹配的 CUDA 版 PyTorch 和 onnxruntime-gpu，保留 NumPy、OpenCV、SciPy 和 Pillow。确认实际启动日志使用 CUDAExecutionProvider。run22.py 使用 CPU。切换视频时重建跟踪器。

### Windows x64 无 Python 部署

解压 [Lite120](ArmorFCN/lite120/Lite120-win64.zip) 或 [OpenVINO FP32](ArmorFCN/liteov/V22-Lite-OpenVINO-win64.zip)，保持模型与 DLL 同目录。需 AVX2、VC++ x64 运行库及 vcomp140.dll。在 Lite120 的程序目录用 **cmd.exe** 运行以下示例。输入假设为 1440×1080、120 FPS 的无文件头 BGR24 数据，不能直接重定向 MP4。

~~~bat
lite_cli.exe 1440 1080 120 hybrid 4 3 < frames.bgr > predictions.jsonl
~~~

hybrid 使用 INT8 检测和 FP32 分类。另有 fp32、int8 两档。参数中的帧率用于时序计算。详见 [Lite120 接口与输出](ArmorFCN/lite120/win64/README.md) 和 [FP32 命令格式](ArmorFCN/liteov/win64/README.md)。

## 数据范围

仓库仅分发模型、部署包、配套代码、配置和说明。视频、训练图片、标注及逐帧记录保留在本地。运行推理请自备视频，复训需要自行准备符合脚本目录结构的数据。原实验覆盖 15 mm 约 5 米平视、24 mm 约 2 米俯拍和 24 mm 约 3 米平视。

## 训练与权重索引

建议在单独的工作副本复训。历史脚本有固定输出目录，部分遇到已有文件会跳过、覆盖或自动改名。先检查 YAML 的 path 和脚本中的设备设置。虚拟环境、依赖安装目录和 Python 缓存未随仓库分发。训练需匹配的 torch、torchvision、ultralytics、onnx，视频导出与核验还需 FFmpeg 和 ffprobe。

### dual 系列

从 dual 目录运行。v1 保存清洗后的 images、labels 和 digits。armor.yaml 的 path 应指向本机 dual/v1。build.py 的参数为每段抽帧数，clean.py 使用 choices.txt 和原人工筛选索引，修改素材后应重新复核索引。直接使用现有 v1 无需重新抽帧。

| 版本 | 训练脚本 | 权重与使用 |
|---|---|---|
| 原双模型 | pose.py、classify.py | runs/armor/weights/best.pt、digits_best.pth。运行 python infer.py input.mp4 output.mp4 生成带标记的视频 |
| dual V2 | train2.py、digit2.py | v2/pose/weights/best.pt、v2/digits.pth。用 eval2.py 评估光照增强，video2.py 输出对比 |
| dual V3 | train3.py、digit3.py | v3/pose/weights/best.pt、v3/digits.pth。依赖 V2 增强图，使用 eval3.py 评估、export_v3.py 批量渲染平滑结果、verify_v3.py 检查视频 |

yolo11n-pose.pt 是初始权重。mobile.pth、first.pth、recover 目录及 last.pt 保留供检查训练过程。默认推理使用各入口实际加载的权重。train3.py 需要 CUDA。部分评估脚本会导入原模型，保留原目录结构。

### ArmorFCN 系列

以下路径相对 ArmorFCN，建议切换到该目录。完整训练依赖 dual/v1，导出 V2 还要有 dual/digits_best.pth。

| 版本 | 训练及导出顺序 | 部署文件 |
|---|---|---|
| V2 / V2.1 | train.py → export_ort.py，时序见 temporal21.py | best.pt 导出 armor.onnx，数字权重导出 digit.onnx |
| V2.2 | v22/fit.py 训练 S、Lite，v22/tiny.py 训练 Tiny，需检查 CUDA 和 v31 样本缓存 | v22 下 S.onnx 或 Lite.onnx 搭配 tiny.onnx，保留对应 pt |
| V3-B | model3b.py → export3b.py | v3b/armor3b.onnx、armor3b_fp16.onnx |
| V3.1 | mine31.py → train31.py → export31.py | v31/stroke.pt、armor31.onnx、armor31_fp16.onnx |
| V3.2 | mine32.py → train32.py → export32.py | v32/stroke.pt、armor32.onnx、armor32_fp16.onnx，保留 config.json |

V3.1 和 V3.2 冻结检测器并训练数字分支。训练前检查 npz 缓存，V3.1 需要 6 份训练、2 份验证，V3.2 需要 12 份训练、2 份验证。V2.2 复测按[报告末尾](ArmorFCN/v22/评测报告.md)准备平级目录，依次运行 compare22.py、quality.py、report.py。复测需要本地原始素材及配套记录。


