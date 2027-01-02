# 实验报告与模型对比

[项目首页](../README.md) · [完整报告索引](../reports/README.md) · [本地复核方法](../evaluation/README.md)

| 想了解的问题 | 分析报告 | 表格数据 |
|---|---|---|
| 同一画面下哪个模型更快，漏检有多少 | [15 种配置的 CPU / GPU 对比](performance.md) | [performance.csv](performance.csv) |
| 10 ms 的时间预算能否满足 | [Fast10 的十项延迟对比](latency.md) | [latency.csv](latency.csv) |
| 哪个版本适合十点定位、远处侧视、连续姿态 | [K10 专项实验](geometry.md) | [geometry.csv](geometry.csv) |
| 哪些包已在两个系统跑通 | [22 个包的功能回归](platforms.md) | [platforms.csv](platforms.csv) |

## 追溯原始实验

- **检测与数字识别**　[CPU 同帧](../reports/cpu.md) · [GPU 同帧](../reports/gpu.md) · [四版本共同帧](../reports/history/ArmorFCN_CPU共同帧对比报告.md) · [V2 完整视频](../ArmorFCN/完整视频评测.md) · [V2.1](../ArmorFCN/v21/评测报告.md) · [V2.2](../ArmorFCN/v22/评测报告.md) · [V3-B](../ArmorFCN/v3b/评测报告.md) · [V3.1](../ArmorFCN/v31/评测报告.md) · [V3.2](../ArmorFCN/v32/评测报告.md)
- **运行性能**　[Fast10 初版](../reports/fast10.md) · [Fast10 v2](../reports/fast10-v2.md) · [Lite120](../ArmorFCN/lite120/评测报告.md) · [Lite OpenVINO](../ArmorFCN/liteov/评测报告.md)
- **十点与姿态**　[核显](../reports/intel.md) · [Lite](../reports/lite.md) · [ESEKF](../reports/esekf.md) · [V4](../reports/v4.md) · [V4.1](../reports/v41.md) · [V4.2](../reports/v42.md)
- **发布验证**　[基础包](../reports/original.md) · [扩展包](../reports/extended.md) · [跨平台](../reports/platforms.md) · [权重清单](../reports/weights.md)

## 如何读数据

功能通过说明程序输出符合检查条件。联合命中率同时检查定位、颜色和数字。点位误差、帧间旋转变化和端到端耗时各有独立单位。请在相同样本、设备和计时范围内对比。这里保存整理时的实验快照，重新运行统计脚本不会自动更新这些表格。
