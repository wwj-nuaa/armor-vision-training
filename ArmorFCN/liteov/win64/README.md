# V2.2-Lite Windows x64 CPU 部署

此包包含 C++ 推理库、示例命令行程序、两份 ONNX 权重和 OpenVINO 2026.5.1 CPU 运行库。需要支持 AVX2 的处理器和 Microsoft Visual C++ x64 运行库（含 OpenMP vcomp140.dll）。保留 DLL 和模型的相对位置。无需 Python。

## 运行

在本目录打开 cmd.exe。输入为连续、无文件头、无行填充的 BGR24 图像。参数依次为宽、高、视频帧率、检测器线程数。帧率用于时序计算，不限速。示例假设有 1440×1080 的原始 BGR 文件。

    lite_cli.exe 1440 1080 120 4 < frames.bgr > predictions.jsonl

如果已安装 FFmpeg，可在 cmd.exe 用二进制管道输入视频，宽高和帧率按实际流填写。示例假设源视频为 1440×1080、120 FPS。

    ffmpeg -v error -i input.mp4 -an -pix_fmt bgr24 -f rawvideo - | lite_cli.exe 1440 1080 120 4 > predictions.jsonl

输出为每帧一行 JSON，frame 从 0 开始，ms 为 DLL 处理耗时，targets 每行目标为 [颜色, x0,y0,x1,y1,x2,y2,x3,y3, 数字, 跟踪ID, 数字证据占比]。颜色 0 红、1 蓝，数字仅 1/3/4/7，证据占比未作概率校准。坐标相对输入图像。程序退出时向 stderr 输出剔除前 8 帧后的计时。总耗时不包括取流、文件和输出。
 
## C++ 嵌入

定义 LITE_CLIENT 后包含 lite.h 并链接 lite.lib，示例见 cli.cpp。一个视频流用一个句柄，同一句柄串行使用。用 lite_create 传入两份模型的绝对宽字符路径及检测线程数，检查返回值后调用 lite_reset 设置帧率。每帧调用 lite_run 传 BGR8 地址、宽高、字节行距、连续的 double[容量][12]、目标容量和 double[7]。返回值为目标数，负数时用 lite_error 读取错误。切换视频后重置，结束调用 lite_destroy。

输入宽高比须不小于 4:3。推理尺寸固定 576×432，等比缩放、上下填充 114。4:3 相机画面无需补边。预处理使用 6 个 OpenMP 线程，检测 4 线程为本次评测设置，分类单线程。前后阶段串行。所有帧逐目标分类，不跳帧。运行库使用 CPU FP32。实际相机精度、端到端帧率和 ROS2 并发性能需要在目标机验证。
