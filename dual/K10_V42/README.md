# K10 V4.2 运行说明

## 模型简介与取舍

保留 V4.1 主干和十点修正头，针对小目标分类及窄侧视补检进行优化。

| 选型要点 | 说明 |
|---|---|
| 优势 | 5 米红 7 窄侧视的共同预测上，时序正确数由 115/145 增至 141/145。 |
| 局限 | 额外轮廓补检的 145 个预测中只有 103 个数字与片源一致。开发时已查看测试片。 |
| 适用场景 | 重点处理远处和侧视的场景，应另行评估误报及多目标切换。 |

[跨平台 CPU 版](../../reports/platforms.md) 使用 CPU。下文硬件要求对应原版。

[项目简介](../../README.md) · [相关实验](../../reports/v42.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)

## 原有说明

使用 Python 安装 requirements.txt 依赖，需 Intel 核显和可用的 OpenVINO GPU 驱动。请保留整个运行包。示例命令如下。

    python run.py "输入.mp4" "新结果.jsonl" --async2

支持 3840×2160 原视频和 1620×690 RGB 区域对应的视频。输出不能已存在。要与评测采样频率一致，60 帧视频添加 --step 3，120 帧视频添加 --step 6。OpenCV 解码与评测的 FFmpeg 缩放可能产生像素差异。命令行还包括读取视频与写 JSON，不宜用其总用时估计纯推理速度。

## 架构

* 核显 OpenVINO FP16 运行 v4_480.onnx，480×208。保留 K10-Lite 边缘拟合和 head41.onnx 的 10 点残差回归。CPU 上使用 ONNX Runtime、PnP 与 ESEKF。
* 小于 48 像素的红方目标使用修正四角裁剪和新训练的 digits42.onnx，蓝方和较大目标沿用 V4.1 的分类路径。支持数字 1、3、4、7。小目标 single 是单帧预测，digit 是时序输出。其他目标未提供 single 时使用 digit。
* 放宽窄侧视局部峰阈值，并检查两侧色差。仅检测到一个小目标时，在附近搜索同色、相似高度的窄轮廓。recovered=true 标记轮廓补检，检测分数 0.25 和初始点权重 0.55 是启发式固定值，没有校准。与主目标无关的同色物体可能被误检。配置沿用宽 141 mm、高 125 mm、板面倾角 15°、相机下俯估计 12°，需要实测内参和安装角才能评估绝对姿态。
* --async2 等待上一请求完成后再接收下一帧，使 CPU 后处理与下一帧核显推理并行。实时相机宜使用最新帧，避免上游积压。离线 run.py 保留每个选定帧。process 每次新建跟踪器，连续视频不要逐帧重复调用 process。

## 在原工程复现

在 dual/K10_V42 下执行。训练依赖原始图像、片源清单、K10_V4/digits.pt 以及上级 env 训练环境。final_compare 的 collect.py 使用旧版检测器生成弱标注，复现采集时应保持 V4.1 的原检测逻辑。extra.npz 已保留。训练命令为 ../env/Scripts/python train42.py。final_compare 下的 compare.py、stats.py、render.py 依次完成测试与渲染，复用 K10_V41/distance_compare/frames 的同帧展示背景，推理重新解码原片。重跑应使用单独的空输出目录副本，避免复用 jsonl 和 reviewed.json 缓存。distance_compare 是首轮试验，正式结果在 final_compare。

## 低延迟模式

    python run.py "输入.mp4" "低延迟结果.jsonl" --steady

--steady 与 --async2 二选一。--steady 使用单线程 OpenCV，独立线程提交核显请求，队列容量 1。文件模式按解码速度处理所有选中帧。固定 150 Hz 测试则在预载数据上调用 stream42.stream(model,seq,hz=150)，seq 每项为帧号、秒时间戳和 RGB 图像。测试包含调度等待，文件模式不强制模拟相机到达时间。实际接相机建议按硬件时间戳供帧。该模式不支持 --compare。
