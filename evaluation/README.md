# 本地评测目录

查看结论请先读[测试汇总](../reports/README.md)。本目录用于复查本机实验，脚本、逐帧记录、截图和缓存仅保存在本地。以下路径均相对项目根目录。

| 子目录 | 主要输入 | 结果 |
|---|---|---|
| benchmark_cpu | 各模型的 JSONL、ArmorFCN 的视频索引和参考框 | metrics.csv、测试报告.md |
| benchmark_gpu | GPU 逐帧记录、CPU 的 metrics.csv、结论.md | metrics.csv、CPU_GPU.csv、CPU与GPU对比报告.md |
| point_review | start.jpg、dual 数据集和 DataQualityAudit 统计 | local.jpg、examples.jpg 等角点复核图 |

## 用现有逐帧记录重新统计

依次执行下面两条命令。第二步依赖第一步的结果。统计会覆盖对应目录中的 CSV 和本地报告，公开报告保持不变。GPU 报告的文字说明从结论.md 读取，重新测速后需核实内容。

~~~powershell
python -X utf8 evaluation/benchmark_cpu/score.py
python -X utf8 evaluation/benchmark_gpu/compare.py
~~~

## 重新推理或检查角点

- CPU 先运行 evaluation/benchmark_cpu/run.py，再运行相同脚本并加 extra 参数。
- GPU 使用 dual/env 中的 Python 运行 evaluation/benchmark_gpu/run.py。设备核验入口是同目录的 verify.py。
- 角点复核先运行 evaluation/point_review/check.py 生成拼图，再运行 evaluation/point_review/demo.py 绘制示例。两步会覆盖原有输出图。

原始视频、训练图片和标注仍在原位置。复查数据质量请查看根目录的 DataQualityAudit。旧日志位于 local/logs 下的 ArmorFCN 和 dual，优化方案位于 local/notes。
