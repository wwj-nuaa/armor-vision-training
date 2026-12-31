from evaluate32 import *
def load(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
s=load('summary')
speed=load('speed')
pos=load('position')
audit=load('audit')
def fetch(rows,k,i='all'):
    return next(r for r in rows if r['model']==k and r.get('video','all')==str(i))
def label(k):
    return {'v31':'V3.1','v32':'V3.2 单板','adj':'V3.2 邻板辅助','v3b':'V3-B','v21':'V2.1'}[k.split('_')[0]]+(' GPU' if k.endswith('cuda') else ' CPU')
def num(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):.3%}'
order=[k+'_'+d for d in ['cpu','cuda'] for k in ['v21','v3b','v31','v32','adj']]
with (out/'评测报告.md').open('w',encoding='utf8') as f:
    def say(x=''):print(x,file=f)
    def row(*v):say('| '+' | '.join(map(str,v))+' |')
    def tab(*v):
        say()
        row(*v)
        row(*['---']*len(v))
    say('# FCN-V3.2 完整视频评测')
    cfg=json.loads((out/'config.json').read_text())
    say('\n**结论**  默认单板模式在 5 米蓝方 4 号视频中识别正确 1,596/1,606，超过 90% 目标。全程 GPU 从 V3.1 的 62.36 FPS 降至 41.08 FPS。若需要稳定 60 FPS，当前 V3.2 无法保证。')
    say('\n同设备逐帧比对确认，V3.2 单板与 V3.1 的颜色、角点、轨迹编号均一致。蓝方 4 号 GPU 上，纠正旧错误 250 次，新增 4 次，两版均错 6 次。训练、验证、测试视频编号未重叠。复核见 verify.log。')
    say('\n## 5 米蓝方 4 号验收')
    say('\n使用 2,665 帧完整测试视频。按所有配置共同匹配的每块装甲板统计。单板模式只使用自己的时序轨迹。可选邻板模式使用相同颜色、相近高度、中心间隔、宽高比和相邻帧一致性推测同车关系，仅辅助小而斜的弱视角。没有使用视频标签、未来帧或人工指定号码。该模式假定同车相邻板同号，多车靠近时可能串号。')
    cm=load('confusion')
    angles=load('aspect')
    tab('配置','正确/总数','准确率','窄板正确/总数','窄板准确率','跳号率','达到 90%')
    for k in order:
        r=fetch(s,k,7)
        n=sum(int(t['count']) for t in cm if t['model']==k and t['video']=='7' and t['prediction']=='4')
        a=next(t for t in angles if t['video']=='7' and t['model']==k and t['band']=='narrow')
        assert abs(n/int(r['common_targets'])-float(r['common_accuracy']))<1e-6
        row(label(k),str(n)+'/'+r['common_targets'],pct(r['common_accuracy']),a['correct']+'/'+a['targets'],pct(a['accuracy']),pct(r['common_flip_rate']),'是' if float(r['common_accuracy'])>=.9 else '否')
    say('\n窄板按参考四角点计算，平均宽度除以平均高度小于 0.65，用作斜视代理，未经相机姿态标定。5 米蓝 4 只有一个测试视频，自动参考漏标和相邻帧相关性均限制了泛化结论。')
    say('\nV3.2 单板在 CPU 和 GPU 上均为 1,596/1,606，达到 99.38%。误识别 10 次，9 次为窄板。邻板辅助额外纠正 5 次，但不作为验收依据。')
    say('\n### 蓝方 4 号全部输出交叉检查')
    say('\n不依赖参考框，直接统计输出为 4 号的比例。这不验证位置，也不能计入漏检。逐目标错误见 blue4_errors.csv，帧号从 0 开始。')
    tab('配置','输出数','读为 4 号','比例','没有正确颜色及数字的帧数')
    for r in load('blue4_all_outputs'):
        row(label(r['model']),r['predictions'],r['digit_4'],pct(r['rate']),r['frames_without_correct_id'])
    say('\n## 模型与训练')
    say(f"\n训练使用 3,375 个样本，其中 854 个为窄板。共 50 轮，验证选中第 40 轮。5 米蓝方 4 号原片仅用于测试。检测器冻结，保留 960×416 输入。高清纹理使用 76% 红蓝通道绝对差和 24% 灰度，在 ONNX 图内按预测角点采样 40×40 图块。训练使用已有训练集的 5 米样本和缩小、模糊后重新检测的 3 米样本。仿射与透视扰动、水平压缩、亮度和噪声增强配合斜视重采样、教师蒸馏。验证集选择权重，未用测试视频训练。CPU 使用 FP32、{cfg['threads']} 线程，GPU 使用 {cfg['gpu'].upper()}。")
    say('\n## 5 米重点结果')
    say('\n两段共 3,782 帧。数字准确率、跳号率、抖动分别按共同目标、共同帧对、共同三帧组汇总。两段仅涉及红 7 和蓝 4。每段只有一种数字，稳定性不能代表多车交会效果。')
    tab('方案','红7准确率','蓝4准确率','合并准确率','合并跳号率','抖动 px','无正确输出帧','FPS')
    for k in order:
        r=fetch(s,k,'5m')
        row(label(k),pct(fetch(s,k,4)['common_accuracy']),pct(fetch(s,k,7)['common_accuracy']),pct(r['common_accuracy']),pct(r['common_flip_rate']),num(r['common_jitter_px']),r['no_correct_color_digit_frames'],num(r['run_fps']))
    say('\n### 5 米补充检查')
    say('\n每帧只取面积最大的输出，按文件夹颜色及数字核对。无输出与错误输出均算失败。该指标不要求几何定位准确，用于交叉检查自动参考漏标造成的偏差。')
    tab('方案','视频','正确帧数','总帧数','颜色及数字正确率','最长连续失败帧')
    for r in load('far_frames'):
        row(label(r['model']),r['video'],r['correct'],r['frames'],pct(r['rate']),r['longest_failure'])
    say('\n### 5 米检测和稳定性')
    say('\n自动参考缺失 1,278 帧，其中大多数来自蓝 4。5 米的未匹配预测比例受漏标影响很大，不能当作实际误检率。')
    tab('配置','参考目标','匹配','未匹配预测比例','漏检代理','红7跳号率','蓝4跳号率')
    for k in order:
        r=fetch(s,k,'5m')
        row(label(k),r['reference'],r['matched'],pct(r['unmatched_pred_rate']),pct(r['miss_rate']),pct(fetch(s,k,4)['common_flip_rate']),pct(fetch(s,k,7)['common_flip_rate']))
    say('\n## 全程推理速度')
    say('\n逐帧交替运行不同推理后端，每段每个后端预热 5 次。耗时反映本次运行环境。每帧顺序轮换，四种模型分别运行 CPU 和 GPU，V3.2 邻板模式在单板结果上追加计时。计入缩放、推理、解码及各自启用的时序处理。GPU 行包括 CPU 图像预处理和结果回传。所有行都排除视频解码、绘图和文件写入。FPS 为平均耗时的倒数。')
    tab('配置','平均 ms','P50 ms','P95 ms','FPS')
    for k in order:
        r=fetch(speed,k)
        assert int(r['frames'])==18664
        row(label(k),*[num(r[x]) for x in ['mean_ms','p50_ms','p95_ms','fps']])
    say('\n## 检测和时序质量')
    r=fetch(s,order[0])
    say(f"\n参考共 {r['reference']} 个自动标注目标。所有配置共同匹配 {r['common_targets']} 个目标、{r['common_pairs']} 对相邻帧、{r['common_triples']} 组三帧。")
    say('\n未匹配预测占全部预测的比例为误检代理值，未匹配参考占全部参考的比例为漏检代理值。参考依赖原项目颜色、轮廓规则，排除 04 视频固定胶带。按颜色一致、外接框 IoU ≥ 0.5 一对一匹配。07 视频远距离蓝方漏标较多，代理值不能解释为真实错误率。')
    tab('方案','预测','匹配','误检代理','漏检代理','平均位置误差 px','平均抖动 px','抖动 P95 px','跳号率','数字准确率','无输出帧')
    for k in order:
        r=fetch(s,k)
        q=fetch(pos,k)
        assert r['common_targets']==q['common_targets']
        row(label(k),r['predictions'],r['matched'],pct(r['unmatched_pred_rate']),pct(r['miss_rate']),num(q['mean_px']),num(r['common_jitter_px']),num(r['common_jitter_p95_px']),pct(r['common_flip_rate']),pct(r['common_accuracy']),r['no_output_frames'])
    say('\n位置误差是相对自动参考角点的平均欧氏距离。抖动为连续三帧中间帧相对两端线性插值的四角点平均距离，单位为原图像素，受真实加速度影响。参考框按相邻帧 IoU ≥ 0.3 关联。跳号率为同一参考目标连续匹配时数字改变的比例，数字真值取源视频目录。仅对所有配置共同匹配的样本比较位置、抖动、跳号、数字准确率。')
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
    say('\n在 ArmorFCN 目录运行下列命令。使用新输出路径。默认单板识别，需同车同号邻板辅助时加 --adjacent。GPU 运行把 cpu 改为 cuda。')
    say('\n```powershell\n../dual/env/Scripts/python.exe run32.py "输入视频.mp4" "结果.jsonl" --device cpu\n```')
    say('\n每行包含帧号、推理耗时和目标列表。track_id 只在当前视频有效，digit_score 为融合证据占比，未做概率校准。run32.py 输出原图坐标，live 目录评测缓存使用 ROI 相对坐标。复评顺序为 speed32.py、evaluate32.py、audit32.py、position32.py、far32.py、blue4check.py、report32.py。speed32.py 会跳过已有完整耗时文件的视频。')

