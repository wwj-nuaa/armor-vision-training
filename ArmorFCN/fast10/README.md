# Fast10 推理入口

## 模型简介与取舍

把 Lite、S、Dual1–3 和五种 FCN 配置封装为统一推理入口。

| 选型要点 | 说明 |
|---|---|
| 优势 | 便于在相同视频上切换十种配置。新版对其中八种提供 --p95 优化。 |
| 局限 | 需要 AVX2。Lite 与 S 不接受 --p95。原始 GPU 实验与发布 CPU 包的环境不同。 |
| 适用场景 | 做延迟对照时选用 [Fast10 v2](../../reports/fast10-v2.md)，使用同一套输入和计时边界。 |

[项目简介](../../README.md) · [相关实验](../../experiments/latency.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)

## 原有说明

适用本项目的 Windows x64 机器。现有环境包含 OpenVINO、ONNX Runtime 和 CUDA 13，原始权重留在原处。目录内的原生 DLL 需要 AVX2。独显推理使用 dual/env 的 Python，要求可用的 NVIDIA CUDA 设备。CPU 版沿用本机系统 Python。

## 直接运行

在 ArmorFCN 文件夹里运行下列 PowerShell 命令。第一条运行纯 CPU，第二条运行独显加速。视频 7 是 5 米蓝方 4 号。

~~~powershell
python infer10.py Lite --device cpu --video 7 --frames 100
..\dual\env\Scripts\python.exe infer10.py V32 --device cuda --video 7 --frames 100
~~~

可选名称为 Dual1、Dual2、Dual3、V2ORT、V21、S、Lite、V3B、V31 和 V32。加上 --output 路径可以保存新的逐帧 JSONL 文件，文件名不能已存在。每行包含耗时和目标列表，目标的前三项为颜色、四角点、数字。颜色 0 为红，1 为蓝。

~~~python
from infer10 import create
model = create("V32", "cuda")
model.reset(fps)
for frame in frames:
    rows = model(frame[680:2060, 300:3540])
~~~

输入为 3240×1380 的 BGR uint8 区域。返回角点坐标以输入区域左上角为原点。每个视频流单独创建实例，切换视频时重置。不要对同一实例并发调用。独显版只在加载时编译预处理内核和创建推理会话，首次运行要预热。

## 实现和复测

- CPU 版使用 OpenVINO FP32。area.cpp 把区域缩放、通道调整和归一化合并，plane.cpp 为 V3.2 合并灰度与红蓝差值。Dual 的检测和分类权重由 export10.py 导出，候选数字同帧组批。
- 独显版 Dual 用 PyTorch CUDA Graph，关闭 cuDNN TF32。ArmorFCN 采用锁页内存、CUDA 预处理和 ONNX Runtime 显式同步，V2 系列分类保留在 CPU。没有按视频编号选择识别逻辑，没有修改原始权重。
- 旧 K10 的正式方案由 k10bench.py 中的 Pose('cuda') 调用现有 K10_compact.onnx，保留 FP32。mixed 和 tensor 属于位姿偏差较大的实验配置。第四代未加入脚本。
- 原生库需要重建时，在 fast10 目录下执行 build.cmd。重建前退出占用 DLL 的程序。完整复测从 ArmorFCN 目录执行下列命令。脚本按视频复用完整 JSONL，改了实现后应先把对应结果目录改名保存。切勿混用不同权重和版本的旧记录。

~~~powershell
python suite10.py before cpu verified report k10
python align10.py
python publish10.py
~~~

inputs.json 固定视频路径与帧数。blocks10.py 和 full10.py 只把完整视频的临时文件改为 JSONL。report10.py 生成数值对照，align10.py 对每段检查相邻帧错位，publish10.py 生成报告。早期独显数据已移入 invalid_early_runs，不参与验收。
