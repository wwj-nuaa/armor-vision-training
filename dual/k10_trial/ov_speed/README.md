# K10 OpenVINO · 整图与分段

比较 OpenVINO 整图和分段执行方式。原实验使用 Intel 核显，跨平台 ZIP 使用 CPU。

| 选型要点 | 说明 |
|---|---|
| 优势 | 可选择 compact 或 split，便于检查不同执行方式的吞吐与延迟。 |
| 局限 | 核显报告不含首次编译、解码和绘制。并发吞吐不能等同单帧延迟。 |
| 适用场景 | 已有 OpenVINO 管线时使用。原版核显路径需先检查驱动。 |

[项目简介](../../../README.md) · [相关实验](../../../reports/intel.md) · [实验目录](../../../experiments/README.md) · [运行包下载](../../../reports/platforms.md)
