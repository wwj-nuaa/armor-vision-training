# ArmorFCN V3-B · 联合输出

将检测、角点与数字预测放入同一推理图，导出文件为 armor3b.onnx。

| 选型要点 | 说明 |
|---|---|
| 优势 | 同帧实验中 GPU 为 107.66 FPS，约为 CPU 的 2.11 倍。 |
| 局限 | 联合命中 341/383，低于 V3.1 的 353/383。GPU P95 仍达 12.871 ms。 |
| 适用场景 | 优先考察独显吞吐量或希望减少模型调用次数时使用。 |

[完整视频评测](评测报告.md)

[项目简介](../../README.md) · [相关实验](../../experiments/performance.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)
