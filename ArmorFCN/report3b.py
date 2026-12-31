from evaluate3b import *
def load(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
s=load('summary')
speed=load('speed')
pos=load('position')
audit=load('audit')
def fetch(rows,k,i='all'):
    return next(r for r in rows if r['model']==k and r.get('video','all')==str(i))
def label(k):
    return {'original':'原双模型','v3b':'V3-B','v21':'V2.1'}[k.split('_')[0]]+(' GPU' if k.endswith('cuda') else ' CPU')
def num(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):.3%}'
order=[k+'_'+d for d in ['cpu','cuda'] for k in ['original','v21','v3b']]
with (out/'评测报告.md').open('w',encoding='utf8') as f:
    def say(x=''):print(x,file=f)
    def row(*v):say('| '+' | '.join(map(str,v))+' |')
    def tab(*v):
        say()
        row(*v)
        row(*['---']*len(v))
    say('# FCN-V3-B 单模型与双模型完整视频评测')
    say()
    say('使用原测试集对应的 8 段完整 4K 视频，每配置 18,664 帧。每段起始清空轨迹。无未来帧、无数字标签输入。FCN 两版本使用 960×416、0.30 阈值及同一套时序逻辑。V3-B 由单个 ONNX 模型同时输出四角点、颜色和数字，V2.1 使用分开的检测与数字模型，原双模型使用 YOLO11n-Pose 640、0.25 阈值及相同来源的 MobileNetV3-Small。')
    say('\n## 本轮结论')
    say('\n本轮 V3-B GPU 平均 90.36 FPS，较 V2.1 GPU 的 59.58 FPS 提高约 51.7%。CPU 优先选 V2.1，平均 58.18 FPS，高于 V3-B 的 46.36 FPS。测速使用相同帧轮换执行，设备负载会影响绝对数值。')
    say('\nV3-B GPU 的共同目标数字准确率为 98.432%，跳号率为 0.217%。但在 5 米红方 7 号和蓝方 4 号，数字准确率分别为 93.215% 和 80.827%，低于 V2.1 GPU 的 99.178% 和 85.772%。远距离识别优先选 V2.1。每段只有一种号码，不能由本次测试推断多车交会时的关联表现。')
    say('\n选中的数字分支阶段权重保留原检测参数，因此 CPU 检测与滤波统计和 V2.1 一致。GPU 选用 FP16，验证时较 FP32 多 1 个预测，匹配数和数字正确数一致。V3-B 运行仅需按设备加载一个 ONNX 文件，不调用单独的数字分类器。')
    say('\n## 模型与训练')
    cfg=json.loads((out/'config.json').read_text())
    say(f"\n训练 244 张、383 个目标，验证 85 张、128 个目标。使用已有检测器初始化，多尺度数字分支融合步长 4、8、16 的特征及独立纹理特征。GPU 训练 30 轮数字分支后再联合微调 6 轮，按两种分辨率下的验证集联合命中率和交叉熵选中 {cfg['stage']} 第 {cfg['epoch']} 轮。测试视频未用于权重及参数选择。")
    say(f"\nV3-B 共有 980,325 个参数。ONNX 图内完成 RGB 归一化和最多 64 个峰值提取。CPU 使用 FP32、{cfg['threads']} 线程，GPU 使用 {cfg['gpu'].upper()}，时序处理在 CPU 执行。文件 tuning.csv 记录各配置在验证图上的原始推理时间，不能直接替代 4K 视频耗时。")
    say('\n## 全程推理速度')
    say('\n逐帧交替运行不同推理后端，每段每个后端预热 5 次。每帧顺序轮换，六个配置分别执行。计入缩放、推理、解码及各自启用的时序处理。GPU 行包括 CPU 图像预处理和结果回传。所有行都排除视频解码、绘图和文件写入。FPS 为平均耗时的倒数。')
    tab('配置','平均 ms','P50 ms','P95 ms','FPS')
    for k in order:
        r=fetch(speed,k)
        assert int(r['frames'])==18664
        row(label(k),*[num(r[x]) for x in ['mean_ms','p50_ms','p95_ms','fps']])
    say('\n## 检测和时序质量')
    r=fetch(s,order[0])
    say(f"\n参考共 {r['reference']} 个自动标注目标。6 个配置共同匹配 {r['common_targets']} 个目标、{r['common_pairs']} 对相邻帧、{r['common_triples']} 组三帧。")
    say('\n未匹配预测占全部预测的比例为误检代理值，未匹配参考占全部参考的比例为漏检代理值。参考依赖原项目颜色、轮廓规则，排除 04 视频固定胶带。按颜色一致、外接框 IoU ≥ 0.5 一对一匹配。07 视频远距离蓝方漏标较多，代理值不能解释为真实错误率。')
    tab('方案','预测','匹配','误检代理','漏检代理','平均位置误差 px','平均抖动 px','抖动 P95 px','跳号率','数字准确率','无输出帧')
    for k in order:
        r=fetch(s,k)
        q=fetch(pos,k)
        assert r['common_targets']==q['common_targets']
        row(label(k),r['predictions'],r['matched'],pct(r['unmatched_pred_rate']),pct(r['miss_rate']),num(q['mean_px']),num(r['common_jitter_px']),num(r['common_jitter_p95_px']),pct(r['common_flip_rate']),pct(r['common_accuracy']),r['no_output_frames'])
    say('\n位置误差是相对自动参考角点的平均欧氏距离。抖动为连续三帧中间帧相对两端线性插值的四角点平均距离，单位为原图像素，受真实加速度影响。参考框按相邻帧 IoU ≥ 0.3 关联。跳号率为同一参考目标连续匹配时数字改变的比例，数字真值取源视频目录。仅对六者共同匹配的样本比较位置、抖动、跳号、数字准确率。')
    say('\n## 目视抽查')
    say('\n沿用上轮每段 8 帧、共 64 帧的目视中心标注，每个模型按完整序列运行后的结果取样。5、3、2 米的中心容差依次为 32、56、72 像素，要求颜色一致。极侧向目标单列忽略。')
    tab('配置','目标','匹配','误检','漏检','忽略','数字正确')
    for k in order:
        a=[r for r in audit if r['model']==k]
        assert len(a)==64
        row(label(k),*[sum(int(r[x]) for r in a) for x in ['targets','matched','false','missed','ignored','digit_correct']])
    say('\n## 各数字识别准确率')
    cm=load('confusion')
    tab('配置','1','3','4','7','整帧无正确颜色和数字输出')
    for k in order:
        scores=[]
        for d in '1347':
            group=[r for r in cm if r['model']==k and r['truth']==d]
            scores.append(pct(sum(int(r['count']) for r in group if r['prediction']==d)/sum(int(r['count']) for r in group)))
        row(label(k),*scores,fetch(s,k)['no_correct_color_digit_frames'])
    say('\n每个视频只有一种颜色和一个号码。整帧指标只要求存在一个颜色和数字正确的输出，不代表所有装甲板定位正确。')
    say('\n## 分视频结果')
    for i,p in videos.items():
        say(f'\n### {i:02}  {p.relative_to(root.parent)}')
        tab('配置','帧数','FPS','误检代理','漏检代理','平均抖动 px','跳号率','数字准确率')
        for k in order:
            r=fetch(s,k,i)
            row(label(k),r['frames'],num(r['run_fps']),pct(r['unmatched_pred_rate']),pct(r['miss_rate']),num(r['common_jitter_px']),pct(r['common_flip_rate']),pct(r['common_accuracy']))
    say('\n## 使用说明')
    say('\n在 ArmorFCN 目录运行下列命令。使用新输出路径。GPU 运行把 cpu 改为 cuda。')
    say('\n```powershell\n../dual/env/Scripts/python.exe run3b.py "输入视频.mp4" "结果.jsonl" --device cpu\n```')
    say('\n每行包含帧号、推理耗时和目标列表。track_id 只在当前视频有效，digit_score 为融合证据占比，未做概率校准。run3b.py 输出原图坐标，live 目录评测缓存使用 ROI 相对坐标。复评顺序为 speed3b.py、evaluate3b.py、audit3b.py、position3b.py、report3b.py。speed3b.py 会跳过已有完整耗时文件的视频。')
