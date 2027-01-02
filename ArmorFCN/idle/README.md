# Fast10 · 空闲环境复测

本地实验比较 nextcpu 和 Dual 系列的预处理、分类及线程策略。

| 选型要点 | 说明 |
|---|---|
| 优势 | 18,664 帧实验中 V32 的 P95 从 13.105 降至 8.411 ms，联合命中率保持 92.121%。 |
| 局限 | 三种 Dual 配置 P95 仍超过 10 ms。发布包调整了处理器调度，需在目标机复测。 |
| 适用场景 | 复核本机优化收益。跨平台实现见 [Fast10 构建目录](../../portability/fast10/README.md)。 |

[项目简介](../../README.md) · [相关实验](../../experiments/latency.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)
