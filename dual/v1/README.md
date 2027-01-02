# Dual V1

本目录是 V1 清洗后的图像、标签和数字数据。训练从 dual/pose.py 和 classify.py 开始，推理权重在 dual/runs/armor/weights 和 dual/digits_best.pth。

| 选型要点 | 说明 |
|---|---|
| 优势 | 四角定位和数字分类可独立检查，便于建立可追溯基线。 |
| 局限 | 同帧联合命中 343/383，低于 V3 的 352/383。 |
| 适用场景 | 复核训练标签、透视变换和基线结果。 |

[项目简介](../../README.md) · [相关实验](../../experiments/performance.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)
