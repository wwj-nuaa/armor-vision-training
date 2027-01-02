# ArmorFCN · 从四角定位到数字识别

本目录根部是 V2 的训练与 ONNX 导出入口。检测器估计装甲板颜色及四角，数字分支处理校正后的图像，后续版本分别改进时序、细节采样与运行效率。

| 选型要点 | 说明 |
|---|---|
| 优势 | V2 可分别检查检测和分类输出。256 帧同帧测试中，V2 的 CPU 均速为 72.86 FPS。 |
| 局限 | V2 联合命中 344/383，低于 V2.2 S 的 356/383，数字错误会影响最终命中。 |
| 适用场景 | 从 V2 复现实验，普通 CPU 部署从 V2.2 开始，远处读数重点对照 V3.2。 |

### 按版本查找

- [V2 原始评测](完整视频评测.md) · [V2.1 时序](v21/README.md) · [V2.2 S 与 Lite](v22/README.md)
- [V3-B](v3b/README.md) · [V3.1](v31/README.md) · [V3.2](v32/README.md)
- [原生 OpenVINO](liteov/README.md) · [Lite120](lite120/README.md) · [Fast10](fast10/README.md) · [P95](p95/README.md) · [空闲复测](idle/README.md)

从本目录运行 train.py 训练 V2，再用 export_ort.py 导出。需要 dual/v1 数据和数字权重，详见[训练指南](../docs/guide.md)。

[项目简介](../README.md) · [相关实验](../experiments/performance.md) · [实验目录](../experiments/README.md) · [运行包下载](../reports/platforms.md)
