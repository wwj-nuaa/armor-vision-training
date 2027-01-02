# Dual V3

基于 V2 的增强数据继续训练，组合 pose/weights/best.pt 与 digits.pth。

| 选型要点 | 说明 |
|---|---|
| 优势 | 本轮 Dual 三版中联合命中最多，达到 352/383，召回率 95.82%。 |
| 局限 | CPU 平均 27.26 FPS，P95 为 44.412 ms。重训依赖 V2 数据。 |
| 适用场景 | 需要优先保留四角检出且可承受两阶段耗时时使用。 |

[项目简介](../../README.md) · [相关实验](../../experiments/performance.md) · [实验目录](../../experiments/README.md) · [运行包下载](../../reports/platforms.md)
