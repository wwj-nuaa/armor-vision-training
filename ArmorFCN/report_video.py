from video_metrics import *
def rows(name):
    with (folder/name).open() as f:return list(csv.DictReader(f))
summary=rows('summary.csv')
speeds=rows('speed.csv')
checks=rows('audit.csv')
labels=dict(original_cpu='原双模型 CPU',original_cuda='原双模型 GPU',ort_cpu='FCN-V2 CPU',ort_cuda='FCN-V2 GPU',ort_cpu_cv1='FCN-V2 CPU（单线程预处理）',ort_cuda_cv1='FCN-V2 GPU（单线程预处理）')
with (root/'完整视频评测.md').open('w',encoding='utf8') as f:
    def say(*args):print(*args,file=f)
    def table(head):
        say('| '+' | '.join(head)+' |')
        say('|'+'---|'*len(head))
    def line(*args):say('| '+' | '.join(map(str,args))+' |')
    def pct(v):return f'{float(v):.3%}'
    def num(v):return f'{float(v):.2f}'
    say('# FCN-V2 完整视频评测\n')
    say('8 段测试视频，每个配置逐帧推理 18,664 帧。使用原始 4K 画面的 3240×1380 区域，检测和分类都在同一设备上推理。原双模型使用 YOLO11n-Pose 640，阈值 0.25。FCN 使用 960×416 输入，阈值 0.30。同用 digits_best.pth 对应的 MobileNetV3-Small，FCN 将单帧裁图合批。\n')
    say('## 独立测速\n')
    say('i9-14900HX、RTX 5060 Laptop GPU。每段均匀取 16 帧，每项预热 10 次，交替顺序计时。默认 OpenCV 6 线程，另测单线程。包含缩放、推理、结果回传、角点解码、透视校正和数字识别。排除读取、解码视频、绘制及写盘。\n')
    table(['配置','帧数','平均 ms','P50 ms','P95 ms','FPS'])
    for r in speeds:line(labels[r['model']],r['n'],*[num(r[k]) for k in ['mean_ms','p50_ms','p95_ms','fps']])
    say('\n## 逐帧结果\n')
    say('全程测速采用单线程 OpenCV，原 CPU 流程与其他评测有并行时段，受负载影响。未匹配预测占全部预测的比例用作误检代理，漏检代理为未匹配参考占全部参考的比例。逐帧参考由原项目颜色和形状规则生成，排除 04 视频的红色胶带，按颜色相同且外接框 IoU ≥ 0.5 一对一匹配。参考会漏标和错标，尤其是 07 视频，不能将代理指标视作真实误检率和漏检率。\n')
    say('角点抖动采用连续三帧中间帧与前后帧插值的四角点平均距离，单位为原始像素，含真实加速度。相邻帧以参考框 IoU ≥ 0.3 关联，跳号率为数字变化的帧对占比。只在四个配置都匹配的目标、帧对和三帧组上比较稳定性。数字真值取视频文件夹编号。\n')
    table(['视频','配置','全程 FPS','未匹配预测','漏检代理','角点抖动 px','P95 px','跳号率','数字准确率','无输出帧','无正确颜色数字帧'])
    for i in ['all',*map(str,videos)]:
        for r in summary:
            if r['video']!=i:continue
            line(i,labels[r['model']],num(r['run_fps']),pct(r['unmatched_pred_rate']),pct(r['miss_rate']),num(r['common_jitter_px']),num(r['common_jitter_p95_px']),pct(r['common_flip_rate']),pct(r['common_accuracy']),r['no_output_frames'],r['no_correct_color_digit_frames'])
    say('\n## 目视抽查\n')
    say('每段等间隔取 8 帧，按画面目视标记可辨目标中心，极侧向目标忽略。颜色必须一致，5、3、2 米中心距离容差分别为 32、56、72 原图像素。此处不使用 IoU。抽查不能推断其余帧的真实错误率。\n')
    table(['配置','目标','匹配','额外预测','漏检','忽略','数字正确'])
    for k in names:
        sub=[r for r in checks if r['model']==k]
        assert len(sub)==64
        line(labels[k],*[sum(int(r[key]) for r in sub) for key in ['targets','matched','false','missed','ignored','digit_correct']])
    say('\n## 视频索引\n')
    for i,p in videos.items():say(f'- {i:02}  {p.relative_to(root.parent)}')
    say('\n详细数据位于 video_results。每个 JSONL 文件按视频帧顺序保存耗时和预测，坐标相对 ROI 左上角。运行 run_ort.py 时输出为原图坐标。')
