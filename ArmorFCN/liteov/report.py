import json,csv,hashlib
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
def load(file):
    with (d/(file+'.csv')).open() as f:return list(csv.DictReader(f))
keys=['Lite','Prep','OV'];labels=dict(zip(keys,['原版 Lite','仅换预处理','C++ OpenVINO']))
ids=[4,7,12,14,20,22,31,35]
times={k:[] for k in keys}
per={}
for i in ids:
    rows=load('frames'+str(i))
    for k in keys:
        data=[r for r in rows if r['model']==k]
        assert [int(r['frame']) for r in data]==list(range(len(rows)//3))
        a=[float(r['total']) for r in data]
        times[k]+=a
        per[k,str(i)]=np.mean(np.array(a)>1000/120)
        with (d/f'{k}_{i}.jsonl').open() as f:assert [json.loads(r)[0] for r in f]==a
summary={(r['model'],r['video']):r for r in load('summary')}
pos={(r['model'],r['video']):r for r in load('position')}
audit=load('audit')
for k in keys:
    assert len(times[k])==18664
    per[k,'all']=np.mean(np.array(times[k])>1000/120)
    print(k,np.mean(times[k]),np.percentile(times[k],[50,95,99]),per[k,'all'])
for name in ['Lite.onnx','tiny.onnx']:
    assert (d/'win64'/name).read_bytes()==(d.parent/'v22'/name).read_bytes()
def f(r,fields):
    return [f"{float(r[x[1:]]):.3%}" if x.startswith('%') else f"{float(r[x]):.3f}" for x in fields.split()]
L=[]
add=L.append
def table(head,rows):
    add('');add('| '+' | '.join(head.split())+' |');add('|'+'---|'*len(head.split()))
    for a in rows:add('| '+' | '.join(map(str,a))+' |')
    add('')
add('# V2.2-Lite 预处理与 C++ OpenVINO 复测')
add('本机 i9-14900HX，Windows x64，CPU FP32。沿用 8 段 4K 视频，每组 18,664 帧。逐帧轮换三组执行顺序，各段预热 8 次后重置跟踪器。逐帧编号、记录数量、耗时及部署权重已核对。')
add('## 处理速度')
table('配置 平均ms P50ms P95ms P99ms FPS 超过8.33ms帧数 超时占比',[[labels[k],f'{np.mean(times[k]):.3f}',*[f'{v:.3f}' for v in np.percentile(times[k],[50,95,99])],f'{1000/np.mean(times[k]):.2f}',sum(np.array(times[k])>1000/120),f"{per[k,'all']:.2%}"] for k in keys])
add('计时从输入已有 3240×1380 BGR 区域开始，到时序输出结束。排除视频解码、截取、Python 调用 DLL 的外部封装、绘制、写盘、ROS2、采集和通信。FPS 为平均耗时倒数，超时按 1000/120 ms 精确计算。本次同批原版作基准，不混入历史批次。')
add('## 平均分段耗时（ms）')
table('配置 预处理 检测 解码 透视裁剪与分类准备 分类 时序 总计',[[labels[r['model']],*f(r,'prep det decode warp cls temporal total')] for r in load('stages') if r['stat']=='mean'])
add('原版用 Python、OpenCV INTER_AREA、ONNX Runtime，OpenCV 和 ORT 各 6 线程。第二组将预处理替换为 C++ 面积加权缩放，缓存权重、融合 RGB 归一化和 CHW 排布，OpenMP 6 线程。第三组再换为 C++ 全流程，OpenVINO 2026.5.1 CPU 单流，检测 4 线程、分类 1 线程。输入 576×432，数字 48×48，每帧均检测并分类。使用原 Lite 和 Tiny 权重、0.30 阈值，无量化、跳帧或跟踪替代检测。')
add('## 精度')
table('配置 匹配数 漏检代理 未匹配预测 匹配数字准确率 共同数字准确率 联合命中率 共同跳号率 共同角点均差px 共同角点P95px',[[labels[k],r['matched'],*f(r,'%miss_rate %unmatched_pred_rate %digit_accuracy %common_accuracy %joint_rate %common_flip_rate'),*f(pos[k,'all'],'mean_px p95_px')] for k in keys for r in [summary[k,'all']]])
r=summary['Lite','all']
add(f"自动参考 {r['reference']} 个，三组共同匹配 {r['common_targets']} 个。按颜色一致、外接框 IoU ≥ 0.5 匹配，剔除 04 固定胶带。联合命中率为正确数字匹配数除以参考总数。角点距离相对自动参考。07 存在漏标，自动指标为代理值。每段视频只有一个号码，无法验证多号码交会。")
def counts(k):
    a=[r for r in audit if r['model']==k]
    assert len(a)==64
    return [labels[k],len(a),*[sum(int(r[v]) for r in a) for v in 'targets matched false missed ignored digit_correct'.split()]]
table('配置 抽查帧数 标记目标 匹配 误检 漏检 忽略 数字正确',[counts(k) for k in keys])
add('## 各视频明细')
table('视频 配置 帧数 平均ms P95ms FPS 超时比例 匹配数 匹配数字准确率 联合命中率',[[i,labels[k],r['frames'],*f(r,'run_ms run_p95_ms run_fps'),f'{per[k,i]:.2%}',r['matched'],*f(r,'%digit_accuracy %joint_rate')] for i in map(str,ids) for k in keys for r in [summary[k,i]]])
add('## 复现')
add('在 liteov 目录用 build.cmd 编译 DLL，cli.cmd 构建示例。依次用 dual/env 的 Python 运行 evaluate.py、quality.py、report.py。evaluate.py 会复用已完成的 frames*.csv 和对应 JSONL，重新计时请使用独立副本并排除旧结果文件。独立运行包说明见 win64/README.md。')
(d/'评测报告.md').write_text('\n'.join(L),encoding='utf-8')
solo=np.loadtxt(d/'solo.csv',delimiter=',',skiprows=1)
assert len(solo)==18664
def solo_row(i):
    a=solo[solo[:,0]==i] if i else solo
    x=a[:,-1]
    if i:assert np.array_equal(a[:,1],np.arange(len(a)))
    return [i or '合计',len(x),f'{x.mean():.3f}',*[f'{v:.3f}' for v in np.percentile(x,[50,95,99])],f'{1000/x.mean():.2f}',sum(x>1000/120),f'{np.mean(x>1000/120):.2%}']
add('## C++ 版独立复测')
table('视频 帧数 平均ms P50ms P95ms P99ms FPS 超时帧数 超时占比',[solo_row(i) for i in ids+[0]])
assert (d/'solo.log').read_text().count('different predictions 0')==8
add('solo.py 仅调用 C++ 版，视频解码请求 4 线程，仍排除解码耗时。所有预测与同批轮换中的 C++ 版逐帧一致。运行负载、解码线程配置和轮换方式不同，不将两次测试差值归因于模型。独立运行平均处理能力超过 120 FPS，P95 高于 8.33 ms，尚未验证 i5-1240P、真实工业相机或 ROS2 并发下的持续帧率。')
add('check.py 核验仅替换预处理后全部帧的预测与原版完全相同。完整 C++ 版与原版在 15 帧的颜色与数字有序列表上存在差异，浮点角点也有微小差异。package_test.py 检查独立 CLI 的 16 帧原区域输入和 16 帧模拟 1440×1080 输入，仅用于接口验证。')
(d/'评测报告.md').write_text('\n'.join(L),encoding='utf-8')
