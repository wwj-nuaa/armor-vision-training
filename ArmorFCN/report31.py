from evaluate31 import *
def load(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
s=load('summary')
speed=load('speed')
pos=load('position')
audit=load('audit')
def fetch(rows,k,i='all'):
    return next(r for r in rows if r['model']==k and r.get('video','all')==str(i))
def label(k):
    return {'v31':'V3.1','v3b':'V3-B','v21':'V2.1'}[k.split('_')[0]]+(' GPU' if k.endswith('cuda') else ' CPU')
def num(x):return f'{float(x):.3f}'
def pct(x):return f'{float(x):.3%}'
order=[k+'_'+d for d in ['cpu','cuda'] for k in ['v21','v3b','v31']]
with (out/'评测报告.md').open('w',encoding='utf8') as f:
    def say(x=''):print(x,file=f)
    def row(*v):say('| '+' | '.join(map(str,v))+' |')
    def tab(*v):
        say()
        row(*v)
        row(*['---']*len(v))
    say('# FCN-V3.1 全视频对比')
    say()
    say('测试包含 8 段 4K 完整视频，每个配置 18,664 帧。三种方案都使用同一时序模块，检测输入为 960×416，中心分数阈值 0.30。V3.1 在同一 ONNX 图中使用高清灰度画面和缩放后的彩色画面，取前 16 个峰值，按预测角点双线性采样 40×40 纹理。')
    cfg=json.loads((out/'config.json').read_text())
    say(f"\nCPU 使用 FP32、{cfg['threads']} 线程，GPU 使用 {cfg['gpu'].upper()}。检测器保持冻结，使用 1,641 个数字样本训练轻量数字分支，其中 1,276 个来自额外抽取的 5 米训练视频。V2.1 的 MobileNetV3 以温度 2 提供软标签，按真值置信度加权。按类别平衡、距离和 V3-B 错误概率重采样。48 轮中按验证表现选择第 13 轮。验证增补视频是 5 米红 1、蓝 3，训练和调参均未读取测试画面。")
    say('\n## 如何选用')
    say('\n优先改善 5 米数字识别时，V3.1 GPU 在共同目标上达到 90.17%，比 V3-B 增加 6.44 个百分点，比 V2.1 增加 0.88 个百分点。红 7 仍以 V2.1 最准，蓝 4 以 V3.1 最准。V3.1 未改善蓝 4 跳号率。CPU 帧率最高的是 V2.1，GPU 帧率最高的是 V3-B。')
    say('\n本轮 5 米同时匹配的目标共 3,073 个。因比较对象发生变化，不能将本轮共同目标准确率与上轮数字直接相减。全程按同一版本的时序模块处理，模型在每段视频开始前清空轨迹。')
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
    say('\n### 外部负载下降后的短片复测')
    say('\n完整评测结束后观察到 GPU 外部负载下降。每段 5 米视频取开头 112 帧，前 16 帧预热，剩余合计 192 帧计时。此结果只反映短片，完整视频结果见下节。')
    tab('配置','平均 ms','P95 ms','FPS')
    for r in load('far_speed_check'):
        row(label(r['name']),num(r['mean_ms']),num(r['p95_ms']),num(r['fps']))
    say('\n## 全程推理速度')
    say('\n逐帧交替运行不同推理后端，每段每个后端预热 5 次。开始测试前 GPU 已有负载，耗时反映本次环境。每帧顺序轮换，六个配置分别执行。计入缩放、推理、解码及各自启用的时序处理。GPU 行包括 CPU 图像预处理和结果回传。所有行都排除视频解码、绘图和文件写入。FPS 为平均耗时的倒数。')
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
    say('\n```powershell\n../dual/env/Scripts/python.exe run31.py "输入视频.mp4" "结果.jsonl" --device cpu\n```')
    say('\n每行包含帧号、推理耗时和目标列表。track_id 只在当前视频有效，digit_score 为融合证据占比，未做概率校准。run31.py 输出原图坐标，live 目录评测缓存使用 ROI 相对坐标。复评顺序为 speed31.py、evaluate31.py、audit31.py、position31.py、far31.py、check31.py、report31.py。speed31.py 会跳过已有完整耗时文件的视频。')

