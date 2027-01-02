# ArmorFCN V2.2 · S 与 Lite

S.onnx 和 Lite.onnx 是两种检测配置，均搭配 tiny.onnx 识别数字。

| 选型要点 | 说明 |
|---|---|
| 优势 | 同帧测试中 Lite 为 113.82 FPS，S 为 107.66 FPS。S 联合命中 356/383，较 Lite 多 12 个。 |
| 局限 | 两者 CPU P95 分别为 12.644 和 13.467 ms。严格要求每帧 10 ms 时需要另测。 |
| 适用场景 | 先用 Lite 跑通，再用 S 检查漏检。训练入口为 fit.py 和 tiny.py。 |

[完整视频评测](评测报告.md) · [原生运行方式](../liteov/README.md)

[项目简介](../../README.md) · [相关实验](../../experiments/performance.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)
