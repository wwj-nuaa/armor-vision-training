# 公开下载与推理测试 · models-v1

[GitHub Release](https://github.com/wwj-nuaa/armor-vision-training/releases/tag/models-v1) · Windows x64 · CPU · Python 3.14.3

当前保留的 12 个 ZIP 和 SHA256SUMS.txt 均由仓库首页的链接下载。每次请求及重定向均未发送 Authorization 或 Cookie。所有 ZIP 均通过 SHA-256 比对和 ZIP 完整性检查，解压到独立目录。

## 测试结果

使用 3 米平视原片，按红、蓝两方和 1、3、4、7 号组合各取连续 4 帧，共 32 帧。Python 输入 3840×2160 MP4。Windows 原生包输入中心裁剪后缩放的 1440×1080 BGR24。

| 下载包 | 匿名下载及校验 | 运行模式 | 输出帧数 | 检查结果 |
|---|---|---|---:|---|
| [ArmorFCN-V2.1.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.1.zip) | 通过 | cpu | 32 | 32/32 帧有颜色及号码相符的目标 |
| [ArmorFCN-V2.2-Lite.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.2-Lite.zip) | 通过 | cpu | 32 | 32/32 帧有颜色及号码相符的目标 |
| [ArmorFCN-V2.2-S.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.2-S.zip) | 通过 | cpu | 32 | 32/32 帧有颜色及号码相符的目标 |
| [ArmorFCN-V2.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V2.zip) | 通过 | cpu | 32 | 32/32 帧有颜色及号码相符的目标 |
| [ArmorFCN-V3-B.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V3-B.zip) | 通过 | cpu | 32 | 32/32 帧有颜色及号码相符的目标 |
| [ArmorFCN-V3.1.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V3.1.zip) | 通过 | cpu | 32 | 32/32 帧有颜色及号码相符的目标 |
| [ArmorFCN-V3.2.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/ArmorFCN-V3.2.zip) | 通过 | cpu | 32 | 32/32 帧有颜色及号码相符的目标 |
| [Dual-V1.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Dual-V1.zip) | 通过 | cpu | 32 | 可解码，32/32 帧有可见标记 |
| [Dual-V2.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Dual-V2.zip) | 通过 | cpu | 32 | 可解码，32/32 帧有可见标记 |
| [Dual-V3.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Dual-V3.zip) | 通过 | cpu | 32 | 可解码，32/32 帧有可见标记 |
| [Lite120-win64.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/Lite120-win64.zip) | 通过 | fp32、hybrid、int8 | 32 | 32/32 帧有颜色及号码相符的目标 |
| [V22-Lite-OpenVINO-win64.zip](https://github.com/wwj-nuaa/armor-vision-training/releases/download/models-v1/V22-Lite-OpenVINO-win64.zip) | 通过 | fp32 | 32 | 32/32 帧有颜色及号码相符的目标 |


JSONL 检查涵盖帧序号、耗时、颜色、数字、角点形状与有限数值。每帧有一个目标符合素材颜色和号码即计为匹配。双模型检查 MP4 解码、分辨率、帧数与新增绿色标记，未逐个核验叠字。短片仅用于功能检查，不能推算精度或帧率。未验证 CUDA 或其他操作系统。

## 依赖环境

分别在新建虚拟环境按包内 requirements.txt 安装。同系列各版本的依赖清单逐字节一致。下列版本用于本次测试。

- onnxenv 采用 numpy 2.6.0、onnxruntime 1.32.0、opencv-python 5.1.0.95、pillow 13.0.0、scipy 1.18.1
- dualenv 采用 numpy 2.6.0、opencv-python 5.1.0.95、pillow 13.0.0、torch 2.16.0、torchvision 0.29.2、ultralytics 8.4.268