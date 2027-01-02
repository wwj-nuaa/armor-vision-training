# V2.2 Lite · 原生 OpenVINO

使用 C++ 和 OpenVINO 在 CPU 上执行 Lite 的 FP32 推理。win64 下保留原生接口。

| 选型要点 | 说明 |
|---|---|
| 优势 | 本机完整视频实验中，平均处理时间从原版 Lite 的 12.731 降至 7.478 ms。 |
| 局限 | P95 仍为 11.692 ms。需匹配处理器指令集、运行库和输入布局。 |
| 适用场景 | 适合已有 C++ 视频链路的应用。跨平台包通过 run_model.py 启动。 |

[Windows 接口说明](win64/README.md)

[项目简介](../../README.md) · [相关实验](评测报告.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)
