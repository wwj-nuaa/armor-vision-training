
## CPU 推理更新

使用 `python run_model.py input.mp4 result.jsonl --model V32 --p95` 启用优化。Dual1、Dual2、Dual3 使用新的图像缩放和灰度归一化，V2ORT、V21、V3B、V31、V32 使用更新的 CPU 推理流程。Lite 与 S 维持原有命令，不加 --p95。此选项不保证特定延迟。模型权重不变。
