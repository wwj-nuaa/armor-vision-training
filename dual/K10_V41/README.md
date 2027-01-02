# K10 V4.1 使用说明

## 模型简介与取舍

在 V4 检测器上加入灯条边缘拟合和坐标残差网络，细化十点。

| 选型要点 | 说明 |
|---|---|
| 优势 | 1,254 个共同可见点的中位误差从 3.0174 降至 0.9361 像素。 |
| 局限 | 两版都只命中 142/143 个目标。独立图像颜色及数字同时正确数由 142 降至 141。 |
| 适用场景 | 检测稳定、需要提高角点像素精度时使用。 |

[跨平台 CPU 版](../../reports/platforms.md) 使用 CPU。下文硬件要求对应原版。

[项目简介](../../README.md) · [相关实验](../../reports/v41.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)

## 原有说明

本版固定 V4 的 480×208 检测器和 digits.onnx。在 RGB 图像上先用 K10-Lite 的四边灯条色差拟合，然后把板面透视展开到 64×64，交给 head41.onnx 输出 20 个坐标残差与 4 个数字分数。对非凸或偏移超过原目标跨度 40% 的结果保留原坐标。小于 48 像素的目标融合两个分类器，窄侧视或低置信度再用本轨迹历史分数。只支持 1、3、4、7。数字分数未做概率校准。

## 运行

Windows 安装 Intel 核显驱动，用 Python 安装 requirements.txt。在本目录执行

    python run.py "源视频.mp4" "新结果.jsonl" --async2

支持 3840×2160 视频（同原实验固定裁剪）或已裁好的 1620×690 视频。输出文件必须尚不存在。默认逐帧，60 FPS 视频加 --step 3 或 120 FPS 加 --step 6 可复现 20 Hz 采样频率。OpenCV 与评测 FFmpeg 解码缩放可能有像素差异。实时部署建议传入已准备好的 RGB ROI，使用 run.process 双请求并按时间顺序更新 Tracker，每路视频独立跟踪。

OpenVINO FP16 核显运行检测器，两个分类与回归网络通过 ONNX Runtime CPU 执行，CPU 完成边缘修正、PnP 和 ESEKF。三个 ONNX 文件及配套代码需同时保留。相机配置沿用宽 141 mm、高 125 mm、倾角 15°、相机下俯估计 12°。部署时需实测内参、畸变和安装角。

## 复现实验

在原工程 dual/K10_V41 下运行。prepare41.py 使用 labels 快照、相邻工程 v1_k10_reviewed 的图像及原片清单。训练仅使用 train，验证集用于选择轮次与修正方案。2 米和 5 米每实例生成最多 32 份，3 米最多 16 份，包含角点抖动、横向降采样、亮度和噪声扰动。固定种子 41，使用 CUDA 训练 45 轮。

    python prepare41.py
    ../env/Scripts/python train41.py
    python validate41.py

进入 distance_compare。compare.py 依赖相邻原版 K10_V4 及 FFmpeg CUDA 解码。stats.py 按两模型共同匹配的人工可见点统计。重新跑新权重应先把旧 jsonl、reviewed.json 和视频输出移到独立备份目录，以免复用已有缓存。render.py 使用 NVENC 和微软雅黑字体。

    python compare.py
    python stats.py
    python side.py
    python render.py
    python speed41.py
