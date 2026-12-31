from evaluate21 import *
def load(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
s=load('summary')
speed=load('speed')
pos=load('position')
audit=load('audit')
def fetch(rows,k,i='all'):
    return next(r for r in rows if r['model']==k and r.get('video','all')==str(i))
def label(k):
    return {'original':'原双模型','ort':'V2','v21':'V2.1'}[k.split('_')[0]]+(' GPU' if k.endswith('cuda') else ' CPU')
def num(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):.3%}'
order=[k+'_'+d for d in ['cpu','cuda'] for k in ['original','ort','v21']]
with (out/'评测报告.md').open('w',encoding='utf8') as f:
    def say(x=''):print(x,file=f)
    def row(*v):say('| '+' | '.join(map(str,v))+' |')
    def tab(*v):
        say()
        row(*v)
        row(*['---']*len(v))
    say('# FCN-V2.1 时序评测')
    say()
    say('使用原测试集对应的 8 段完整 4K 视频，每配置 18,664 帧。每段起始清空轨迹。无未来帧、无数字标签输入。FCN 两版本共用 ONNX 权重、0.30 阈值和相同分类输出，原双模型使用 YOLO11n-Pose 640、0.25 阈值及相同来源的 MobileNetV3-Small。')
    say('\n## 全程推理速度')
    say('\n逐帧交替运行不同推理后端，每段每个后端预热 6 次。V2 和 V2.1 同步计时，V2 截止到数字分类与解码结束，V2.1 再计入 CPU 关联、滤波和数字融合。GPU 行包括 CPU 图像预处理和结果回传。所有行都排除视频解码、绘图和文件写入。FPS 为平均耗时的倒数。')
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
    say('\n## 分视频结果')
    for i,p in videos.items():
        say(f'\n### {i:02}  {p.relative_to(root.parent)}')
        tab('配置','帧数','FPS','误检代理','漏检代理','平均抖动 px','跳号率','数字准确率')
        for k in order:
            r=fetch(s,k,i)
            row(label(k),r['frames'],num(r['run_fps']),pct(r['unmatched_pred_rate']),pct(r['miss_rate']),num(r['common_jitter_px']),pct(r['common_flip_rate']),pct(r['common_accuracy']))
    say('\n## 使用说明')
    say('\n在 ArmorFCN 目录运行下列命令。使用新输出路径。GPU 运行把 cpu 改为 cuda。')
    say('\n```powershell\n../dual/env/Scripts/python.exe run_v21.py "输入视频.mp4" "结果.jsonl" --device cpu\n```')
    say('\n每行包含帧号、推理耗时和目标列表。track_id 只在当前视频有效，digit_score 为融合证据占比，未做概率校准。run_v21.py 输出原图坐标，live 目录评测缓存使用 ROI 相对坐标。复评顺序为 speed21.py、evaluate21.py、audit21.py、position21.py、report21.py。speed21.py 会跳过已有完整耗时文件的视频。')
