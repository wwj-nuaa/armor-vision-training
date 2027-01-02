# Armor-P2 · 红蓝装甲板检测

使用 ONNX 模型返回装甲板检测框、颜色和置信度。

| 选型要点 | 说明 |
|---|---|
| 优势 | 256 帧中定位与颜色正确 374/383 个目标。GPU 专项实验从 CPU 的 7.55 提升到 53.97 FPS。 |
| 局限 | 没有数字和关键点输出。自动参考下检测精确率为 76.95%，需复核额外预测。 |
| 适用场景 | 适合只需要红蓝位置的检测流程。发布 CPU 包请按对应平台安装。 |

[跨平台安装指南](../../portability/README.md)。原版 Windows 拖放操作见本地 `使用说明.md`。

[项目简介](../../README.md) · [相关实验](../../experiments/performance.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)
