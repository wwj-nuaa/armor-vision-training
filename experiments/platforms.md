# 22 个发布包的功能回归

[结果 CSV](platforms.csv) · [原始测试和下载](../reports/platforms.md) · [返回实验目录](README.md)

以下为 platforms-v1 的历史测试，单元格为通过配置数 / 测试配置数。两台自动测试机各用 8 帧合成视频，Windows 11 用本地重打包版本及 32 帧实拍视频。检查帧序、结果格式、数值和检出情况。此表不衡量准确率、实时性或显卡兼容性。

| 推理包 | Windows Server 2022 | Ubuntu 22.04 | Windows 11 实拍 |
| --- | ---: | ---: | ---: |
| Armor-P2 | 1/1 | 1/1 | 1/1 |
| ArmorFCN-V2 | 1/1 | 1/1 | 1/1 |
| ArmorFCN-V2.1 | 1/1 | 1/1 | 1/1 |
| ArmorFCN-V2.2-Lite | 1/1 | 1/1 | 1/1 |
| ArmorFCN-V2.2-S | 1/1 | 1/1 | 1/1 |
| ArmorFCN-V3-B | 1/1 | 1/1 | 1/1 |
| ArmorFCN-V3.1 | 1/1 | 1/1 | 1/1 |
| ArmorFCN-V3.2 | 1/1 | 1/1 | 1/1 |
| ArmorVision | 1/1 | 1/1 | 1/1 |
| Dual-V1 | 1/1 | 1/1 | 1/1 |
| Dual-V2 | 1/1 | 1/1 | 1/1 |
| Dual-V3 | 1/1 | 1/1 | 1/1 |
| Fast10 | 18/18 | 18/18 | 18/18 |
| K10-Lite | 3/3 | 3/3 | 3/3 |
| K10-Lite-ESEKF | 1/1 | 1/1 | 1/1 |
| K10-ONNX | 1/1 | 1/1 | 1/1 |
| K10-OpenVINO | 2/2 | 2/2 | 2/2 |
| K10-V4 | 1/1 | 1/1 | 1/1 |
| K10-V41 | 1/1 | 1/1 | 1/1 |
| K10-V42 | 1/1 | 1/1 | 1/1 |
| Lite120 | 3/3 | 3/3 | 3/3 |
| V22-Lite-OpenVINO | 1/1 | 1/1 | 1/1 |

[Fast10 v2](../reports/fast10-v2.md) 后续单独发布，沿用 18 个 ONNX 文件，更新 8 种 CPU 推理路径。新版的三组测试各通过 18 种配置，Windows 11 使用同一发布 ZIP。
