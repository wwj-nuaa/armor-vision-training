# Windows 与 Ubuntu 22.04 逐包功能测试

**[Fast10 v2 下载与测试报告](fast10-v2.md)** · [Windows](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Windows-x64.zip) · [Ubuntu 22.04](https://github.com/wwj-nuaa/armor-vision-training/releases/download/fast10-v2/Fast10-Ubuntu-22.04-x64.zip)。本次更新 8 种 CPU 推理配置，原版下载仍保留。

[下载全部运行包](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/platforms-v1) · [44 个 ZIP 的 SHA-256](platforms/SHA256SUMS.txt) · [查看测试任务](https://github.com/wwj-nuaa/armor-vision-training/actions/runs/53166083250) · [原始精度和速度测试](README.md)

**22 个模型包分别在 Windows 和 Ubuntu 22.04 上完成解压与 CPU 推理。** 每个系统检查 44 种配置。这里的通过表示命令执行成功，输出帧数和帧号符合输入，JSON 数值有限，检测结果包含预期字段，且整段视频中检出了目标。每个系统以同一段 8 帧合成视频作功能检查。Windows 另用本地 32 帧实拍视频复核。测试不涵盖 CUDA、核显加速、ARM、实机帧率或姿态精度。

## 按系统下载

| 模型 | Windows x64 | Ubuntu 22.04 x64 | 测试配置数 |
|---|---|---|---:|
| Armor-P2 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Armor-P2-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Armor-P2-Ubuntu-22.04-x64.zip) | 1 |
| ArmorFCN-V2 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2-Ubuntu-22.04-x64.zip) | 1 |
| ArmorFCN-V2.1 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.1-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.1-Ubuntu-22.04-x64.zip) | 1 |
| ArmorFCN-V2.2-Lite | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-Lite-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-Lite-Ubuntu-22.04-x64.zip) | 1 |
| ArmorFCN-V2.2-S | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-S-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V2.2-S-Ubuntu-22.04-x64.zip) | 1 |
| ArmorFCN-V3-B | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3-B-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3-B-Ubuntu-22.04-x64.zip) | 1 |
| ArmorFCN-V3.1 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.1-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.1-Ubuntu-22.04-x64.zip) | 1 |
| ArmorFCN-V3.2 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.2-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorFCN-V3.2-Ubuntu-22.04-x64.zip) | 1 |
| ArmorVision | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorVision-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/ArmorVision-Ubuntu-22.04-x64.zip) | 1 |
| Dual-V1 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V1-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V1-Ubuntu-22.04-x64.zip) | 1 |
| Dual-V2 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V2-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V2-Ubuntu-22.04-x64.zip) | 1 |
| Dual-V3 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V3-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Dual-V3-Ubuntu-22.04-x64.zip) | 1 |
| Fast10 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Fast10-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Fast10-Ubuntu-22.04-x64.zip) | 18 |
| K10-Lite | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-Ubuntu-22.04-x64.zip) | 3 |
| K10-Lite-ESEKF | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-ESEKF-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-Lite-ESEKF-Ubuntu-22.04-x64.zip) | 1 |
| K10-ONNX | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-ONNX-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-ONNX-Ubuntu-22.04-x64.zip) | 1 |
| K10-OpenVINO | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-OpenVINO-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-OpenVINO-Ubuntu-22.04-x64.zip) | 2 |
| K10-V4 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V4-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V4-Ubuntu-22.04-x64.zip) | 1 |
| K10-V41 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V41-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V41-Ubuntu-22.04-x64.zip) | 1 |
| K10-V42 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V42-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/K10-V42-Ubuntu-22.04-x64.zip) | 1 |
| Lite120 | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Lite120-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/Lite120-Ubuntu-22.04-x64.zip) | 3 |
| V22-Lite-OpenVINO | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/V22-Lite-OpenVINO-Windows-x64.zip) | [通过 · ZIP](https://github.com/wwj-nuaa/armor-vision-training/releases/download/platforms-v1/V22-Lite-OpenVINO-Ubuntu-22.04-x64.zip) | 1 |

## 安装和运行

选择上表中的一个 ZIP，解压并进入包含 run_model.py 的目录。使用 64 位 Python 3.11 创建独立环境。首次安装需要联网。Windows 建议安装 Microsoft Visual C++ x64 运行库。Ubuntu 22.04 请先准备 Python 3.11 和对应 venv，默认 Python 3.10 未在本次验证范围内。Fast10 和两款原生 Lite 包使用 AVX2。Linux 版已附编译好的共享库或程序，无需手工编译。K10 采用 CPU 路径，无需 Intel 核显。

**Windows PowerShell**

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_model.py input.mp4 result.jsonl
~~~

**Ubuntu 22.04**

~~~bash
sudo apt-get install libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_model.py input.mp4 result.jsonl
~~~

对于 Dual 和 ArmorVision，建议按 ZIP 内 README 在安装 requirements.txt 前先装 CPU 专用 PyTorch，避免下载额外 GPU 依赖。将 input.mp4 换成自备的 3840×2160 视频，输出指定新文件名。每帧一行 JSON，框与角点坐标约定见各包 README。Armor-P2 使用 ONNX，只读位置和颜色。K10 换相机后需要重新检查内参与几何假设。旧版 models-v1、models-v2 的启动方式与硬件要求仍按对应旧包说明执行。

## 测试条件

- Windows 自动测试为 Windows Server 2022，系统标识为 Windows-10-10.0.20348-SP0，Python 3.11.9。Ubuntu 自动测试为 Linux-6.8.0-1077-azure-x86_64-with-glibc2.35，Python 3.11.18，使用 GitHub 的 ubuntu-22.04 镜像。工作流在每个系统安装所需依赖的合集，各 ZIP 在独立目录解压。
- [合成片生成器](../portability/fixture.py) 在两个系统分别生成 3840×2160、30 FPS 的短片，包含移动的红蓝数字 1 图案。通过[测试程序](../portability/verify.py)逐个运行。输出中检测到框不代表颜色、数字或关键点都正确。
- Windows 本地实拍复核使用 Windows-11-10.0.26300-SP0，Python 3.14.3。约 3 米平视，红蓝双方各 1、3、4、7 号，每组连续 4 帧。使用相同构建脚本在本机生成的 Windows 包，依赖与 CI 有差别。未把原始视频上传到 GitHub。
- 每列记录“检出目标的帧数 / 总帧数”和所有帧的候选框总数。P95 是 Fast10 的一种运行选项，本表没有测量延迟百分位。配置列参数可直接追加到命令行。

| 模型 | 模式 | Windows 合成片 | Ubuntu 合成片 | Windows 实拍 |
|---|---|---:|---:|---:|
| Armor-P2 | 默认 | 8/8 · 8 框 | 8/8 · 9 框 | 32/32 · 56 框 |
| ArmorFCN-V2 | 默认 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| ArmorFCN-V2.1 | 默认 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| ArmorFCN-V2.2-Lite | 默认 | 8/8 · 13 框 | 8/8 · 13 框 | 32/32 · 48 框 |
| ArmorFCN-V2.2-S | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| ArmorFCN-V3-B | 默认 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| ArmorFCN-V3.1 | 默认 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| ArmorFCN-V3.2 | 默认 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| ArmorVision | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 54 框 |
| Dual-V1 | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Dual-V2 | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Dual-V3 | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model Lite | 8/8 · 13 框 | 8/8 · 13 框 | 32/32 · 48 框 |
| Fast10 | --model S | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model Dual1 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model Dual1 --p95 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model Dual2 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model Dual2 --p95 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model Dual3 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model Dual3 --p95 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| Fast10 | --model V2ORT | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V2ORT --p95 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V21 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V21 --p95 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V3B | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V3B --p95 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V31 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V31 --p95 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V32 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| Fast10 | --model V32 --p95 | 8/8 · 15 框 | 8/8 · 15 框 | 32/32 · 47 框 |
| K10-Lite | --mode fast | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 45 框 |
| K10-Lite | --mode edge | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 45 框 |
| K10-Lite | --mode pure | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 46 框 |
| K10-Lite-ESEKF | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 45 框 |
| K10-ONNX | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 45 框 |
| K10-OpenVINO | --mode compact | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 45 框 |
| K10-OpenVINO | --mode split | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 45 框 |
| K10-V4 | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 47 框 |
| K10-V41 | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 47 框 |
| K10-V42 | 默认 | 8/8 · 16 框 | 8/8 · 16 框 | 32/32 · 47 框 |
| Lite120 | --mode hybrid | 8/8 · 13 框 | 8/8 · 15 框 | 32/32 · 48 框 |
| Lite120 | --mode int8 | 8/8 · 13 框 | 8/8 · 15 框 | 32/32 · 48 框 |
| Lite120 | --mode fp32 | 8/8 · 15 框 | 8/8 · 16 框 | 32/32 · 48 框 |
| V22-Lite-OpenVINO | 默认 | 8/8 · 15 框 | 8/8 · 16 框 | 32/32 · 48 框 |

## 兼容性复测

[首轮测试](https://github.com/wwj-nuaa/armor-vision-training/actions/runs/53161898721)中，Windows Server 2022 上 Lite120 的 hybrid 和 int8 模式出现原生进程管道中断。Windows 版启动脚本将这两个模式的 oneDNN 指令集上限设为 AVX2 后，两个模式均在本轮通过，未切换为 fp32。不同运行器的硬件可能不同，尚未单独确认故障根因。

## 可复核记录

[Windows JSON](platforms/windows-2022.json) · [Ubuntu JSON](platforms/ubuntu-22.04.json) · [本机 JSON](platforms/windows-real.json) · [Windows 依赖](platforms/windows-2022.txt) · [Ubuntu 依赖](platforms/ubuntu-22.04.txt)

CI 记录包含测试的 ZIP 哈希、视频哈希和每项检查结果。本机另行生成的 22 个 ZIP 与发布包的 SHA-256 不同，本机记录仅用于补充实拍场景，下载校验以 CI 的 SHA256SUMS.txt 为准。
