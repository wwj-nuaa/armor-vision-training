# Lite120 CPU 推理包

Windows x64，需 AVX2 和 Microsoft Visual C++ x64 运行时（含 vcomp140.dll）。运行库和权重放在同一目录。CPU 单流，固定检测输入 576×432，分类输入 48×48。无需 Python。

在 cmd.exe 中运行，原始输入为 BGR24，逐行连续且无文件头。示例如下。

    lite_cli.exe 1440 1080 120 hybrid 4 3 < frames.bgr > predictions.jsonl
    lite_cli.exe 1440 1080 120 int8 4 3 < frames.bgr > predictions.jsonl
    lite_cli.exe 1440 1080 120 fp32 4 3 < frames.bgr > predictions.jsonl

参数依次为图像宽、高、源帧率、模型组合、检测线程数、预处理线程数。帧率用于跟踪，程序按输入就绪速度处理，不自行限速。使用 FFmpeg 时可将解码后 BGR24 数据通过二进制管道送入。支持宽高比至少为 4:3 的输入。

| 模式 | 检测 | 分类 |
|---|---|---|
| fp32 | Lite.onnx | tiny.onnx |
| hybrid | Lite.xml 与 Lite.bin | tiny.onnx |
| int8 | Lite.xml 与 Lite.bin | tiny.xml 与 tiny.bin |

量化模型为 NNCF 混合精度，部分算子仍采用浮点。ONNX 为原有 FP32 权重。输出 JSONL 的 frame 从 0 起，ms 为 DLL 内耗时，targets 的每行是 [颜色, x0,y0,x1,y1,x2,y2,x3,y3, 数字, 跟踪ID, 数字证据占比]。坐标相对当前输入，颜色 0 红、1 蓝，数字仅支持 1/3/4/7。证据占比不是校准概率。

使用 C++ 调用时定义 LITE_CLIENT 后包含 lite.h，链接 lite120.lib，参考 cli.cpp。每个视频流一个句柄，调用 lite_create 传入两份模型的绝对路径及检测线程数，再调用 lite_threads 设置预处理线程数，默认库值为 6。通过 lite_reset 设置实际帧率或切换视频。每帧串行调用 lite_run，返回负值时用 lite_error 查询。结束调用 lite_destroy。计时数组为预处理、检测、解码、裁剪、分类、时序及总计，单位 ms。

测试在 i9-14900HX 上完成，实际相机和 ROS2 并发负载在目标设备上需要单独验证。
