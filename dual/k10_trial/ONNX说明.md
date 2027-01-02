# K10 ONNX 单模型
K10_pose.onnx 使用标准 ONNX opset 17。一个文件包含 K10、NMS、图内平面 PnP、透视采样和 V3 数字分类。无需 PT 权重或外部 solvePnP。推理示例见 onnx_infer.py。运行 python show_onnx.py 读取工作区 16 号视频并生成演示，需 numpy、opencv-python、onnxruntime、pillow、ffmpeg 及 Windows 微软雅黑。compare_geometry.py 另用旧解算器做离线对照，未参与演示。重新导出时在 dual/k10_trial 下运行 ../env/Scripts/python export_pose.py。
## 输入输出
输入 rgb 为 uint8 [1,690,1620,3] RGB。原 3840×2160 帧先裁剪 [680:2060,300:3540] 再缩小一半。输出坐标均以此 1620×690 图为准。每个张量首维为 4，先筛 scores > 0.28，再按 valid 取姿态。低分行不应读取。
- boxes 为 xyxy，scores 为检测分数，team 为 0 红 1 蓝，points 为 [4,10,3] 的 x y 分数。
- digit_probs 四列依次为 1、3、4、7。没有未知号码类别。
- rotation 为 [4,3,3] 的板到相机旋转，translation 为 [4,3]，满足相机坐标 = R × 板坐标 + t。外法线为 -R 第三列。演示在模型外将 R 转为显示角度并绘图。
- rms 是使用点重投影均方根像素误差，used 为分数至少 0.5 的点数，valid 为解算有效标志，ambiguous 表示两候选精化后的法线差向量长度大于 0.1 且 RMS 差小于 0.35 px。无时序消歧。
## 限制
相机假设与十点模板在导出时固化。原图焦距 2400 px，主点在中心，零畸变，板高为单位长度。平移量不代表米。变更标定需重新导出，非零畸变应先校正并更新内参。使用局部仿射初始化、两种深度符号、五步阻尼高斯牛顿最小化透视重投影误差。与旧 IPPE + LM 不保证同解。图内最多输出四个目标。单板可见点过少时 valid 为假。
onnx_stats.json 中各三元素数组为中位数、P95、最大值。cpu_ms 为 CPU 六线程、含颜色转换的单次调用，未计解码绘图，运行时同时编码视频。
