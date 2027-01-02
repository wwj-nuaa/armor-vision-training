# Dual 与 K10 · 关键点及数字识别

Dual 先预测四角和颜色，再矫正装甲板图像并识别数字。K10 分支使用十个关键点，为位姿求解提供更多几何约束。

| 选型要点 | 说明 |
|---|---|
| 优势 | 可分别检查角点、数字和时序误差。Dual3 在同帧实验中检出 95.82% 的参考目标。 |
| 局限 | 定位误差会传给分类器。十点预测还需校准相机、核实物理模板和有效性标志。 |
| 适用场景 | 研究分阶段训练可从 V1 开始。需要位姿时选择 K10 系列。 |

### 实验路线

- 四角与数字　[V1](v1/README.md) → [V2](v2/README.md) → [V3](v3/README.md)
- 十点与运行优化　[K10 / ONNX](k10_trial/README.md) · [OpenVINO](k10_trial/ov_speed/README.md) · [Lite](k10_trial/lite/README.md) · [ESEKF](k10_trial/lite/esekf/README.md)
- 定位与远距改进　[V4](K10_V4/README.md) → [V4.1](K10_V41/README.md) → [V4.2](K10_V42/README.md)

[训练顺序和权重位置](../docs/guide.md) · [十点专项对比](../experiments/geometry.md)

[项目简介](../README.md) · [相关实验](../experiments/performance.md) · [实验目录](../experiments/README.md) · [运行包下载](../reports/platforms.md)
