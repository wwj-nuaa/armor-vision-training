# 跨平台运行指南

[按模型和系统下载](../reports/platforms.md) · [平台 Release](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/platforms-v1)

## 选择包

优先从带系统后缀的 ZIP 开始。Windows 选 Windows-x64，Ubuntu 22.04 选 Ubuntu-22.04-x64。无需克隆仓库，首次安装依赖需要联网。旧版发布包继续保留，命令与硬件要求请查各自的说明。

| 用途 | 建议入口 | 输出 |
|---|---|---|
| 只检测红蓝框 | Armor-P2 | ONNX 检测，原图坐标，无数字 |
| CPU 四角点与数字 | ArmorFCN-V2.2-Lite、ArmorFCN-V2.2-S | 原图坐标、颜色和数字 |
| 分类与检测分开使用 | Dual-V1、Dual-V2、Dual-V3、ArmorVision | Dual 提供角点，ArmorVision 提供框 |
| 十点和位姿 | K10-ONNX、K10-V42 | 1620×690 裁剪坐标，位姿需单独验证标定 |
| 运行优化对照 | Fast10、Lite120、V22-Lite-OpenVINO | 需要 AVX2。Fast10 输出裁剪区域坐标，原生 Lite 输出 1440×1080 坐标 |

## 环境准备

本批次使用 64 位 Python 3.11。所有命令均在解压后的运行包根目录执行。输出路径需尚不存在。可在同一系统内复用已装齐所需依赖的环境，切换系统后请重新建环境。

### Windows x64

建议安装 Microsoft Visual C++ x64 运行库。使用 PowerShell，无需更改执行策略。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_model.py "input.mp4" "result.jsonl"
Get-Content result.jsonl -First 1
~~~

### Ubuntu 22.04 x86_64

先准备 Python 3.11 和对应的 venv 模块。已安装 uv 时也可用 uv venv --python 3.11 --seed .venv 创建环境，跳过下方第二行。无需安装核显驱动或自行编译动态库。

~~~bash
sudo apt-get install libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_model.py "input.mp4" "result.jsonl"
head -n 1 result.jsonl
~~~

使用 Dual 系列和 ArmorVision 时，建议在安装 requirements.txt 之前用同一个虚拟环境的 Python 安装 CPU 版 PyTorch。Windows 下将 python 替换为 .\.venv\Scripts\python.exe，Ubuntu 下替换为 .venv/bin/python。

~~~shell
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
~~~

## 输入与输出

优先用 3840×2160、BGR 解码正常的 MP4。原生 Lite 也支持 1440×1080。请给每次运行指定新输出路径。使用 python run_model.py --help 查看当前包可用的选项。

- 每行 JSON 对应一帧，frame 从 0 起。目标列表见 detections、results 或 targets，字段与包内 README 一致。列表为空表示该帧没有检出目标。
- K10 使用 4K 时先截取 x=300 到 3540、y=680 到 2060 的区域并缩小一半。映射回原图为 (2x+300, 2y+680)。如果使用已裁好的输入，需自行记录裁剪与缩放方式。
- Fast10 的角点映射回原图为 (x+300, y+680)。原生 Lite 将 4K 居中裁成 2880×2160 后等比减半，对应 (2x+480, 2y)。直接输入 1440×1080 时无需换算。
- 数字仅支持 1、3、4、7。不同相机需重新核对焦距、畸变、安装角、板尺寸和有效视野。姿态可能无有效解。

## 从源码复核

[构建与测试工作流](../.github/workflows/platforms.yml) 按 SHA-256 锁定前两次发布的输入包。使用 GitHub Actions 手动运行 Platform package tests，会在 Windows Server 2022 和 Ubuntu 22.04 两台运行器分别生成并测试 22 个包。测试不需要原始数据，合成样本由 fixture.py 生成。

Linux 的 [CMake 工程](CMakeLists.txt) 生成两个原生程序和三个 Fast10 共享库。程序通过启动脚本定位当前环境内 OpenVINO 的 libs 目录。Windows 复用原发布包的原生二进制。两个系统均以 CPU 模式测试。独显、核显、ARM 和其他版本系统请另行验证。
