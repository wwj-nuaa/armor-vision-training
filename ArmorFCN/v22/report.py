from pathlib import Path
import csv,hashlib,numpy as np
d=Path(__file__).resolve().parent
def rows(name):
    with (d/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
for r in rows('baseline_hash'):
    assert hashlib.sha256(Path(r['Path']).read_bytes()).hexdigest().upper()==r['Hash']
keys=['V21','V21Tiny','S','Lite']
labels=dict(zip(keys,['V2.1','V2.1 + Tiny*','V2.2-S + Tiny','V2.2-Lite + Tiny']))
stats={(r['model'],r['video']):r for r in rows('summary')}
audit=rows('audit')
pos={r['model']:r for r in rows('position') if r['video']=='all'}
lines=[]
def line(x=''):lines.append(x)
def table(header,rr):
    line();line('| '+' | '.join(header.split())+' |');line('|'+'---|'*len(header.split()))
    for a in rr:line('| '+' | '.join(map(str,a))+' |')
    line()
def fmt(r,cols):
    return [f'{float(r[c])*100:.2f}%' if '%' in s else f'{float(r[c]):.3f}' for s in cols.split() for c in [s.strip('%')]]
line('# ArmorFCN V2.2 八段视频 CPU 对照实验')
line('i9-14900HX，ONNX Runtime CPU FP32，OpenCV 和 ORT 各设 6 线程。八段 4K 视频每种组合 18,664 帧，原图截取同一 3240×1380 区域。按帧轮换三个独立流程的运行顺序，每段预热 6 次，重置跟踪器。耗时从已有区域开始，到时序处理结束，不含采集、解码、截取、绘制和写盘。FPS 为平均耗时的倒数，不能推算 i5-1240P 上的实机帧率。')
line('## 总体表现')
table('组合 平均ms P95ms P99ms FPS 漏检代理 未匹配预测 共同数字准确率 联合命中率 共同角点均差px 共同跳号率',[[labels[k],*fmt(stats[k,'all'],'run_ms run_p95_ms p99_ms run_fps %miss_rate %unmatched_pred_rate %common_accuracy %joint_rate'),*fmt(pos[k],'mean_px'),*fmt(stats[k,'all'],'%common_flip_rate')] for k in keys])
line('带星号的组合复用同帧 V2.1 的检测和透视裁剪，计时按共享阶段加独立分类及跟踪阶段合成。其余三组合独立执行。所有组合都逐帧分类，检测阈值 0.30。无按需跳帧、量化或动态 ROI。')
s=stats['V21','all']
line(f"自动参考共 {s['reference']} 个目标，四组共同匹配 {s['common_targets']} 个。按颜色一致、外接框 IoU ≥ 0.5 一对一匹配，剔除 04 固定胶带。联合命中率为匹配且数字正确的数量除以全部参考目标。角点误差相对自动参考计算。数字取视频目录，每段只有一个号码。自动参考存在漏标，尤其是 07，不能视为完整真值。")
line('## 既有抽查标记复核')
def counts(k):
    a=[r for r in audit if r['model']==k]
    n,m,f,l,c=[sum(int(r[v]) for r in a) for v in 'targets matched false missed digit_correct'.split()]
    return [labels[k],len(a),n,m,f,l,c,f'{c/n:.2%}']
table('组合 帧数 目标 匹配 误检 漏检 数字正确 联合命中率',[counts(k) for k in keys])
line('## 平均分段耗时（ms）')
table('组合 预处理 检测 解码 裁剪及分类准备 分类及映射 时序 总计',[[labels[r['model']],*fmt(r,'prep det decode warp cls temporal total')] for r in rows('stages') if r['stat']=='mean'])
line('第一轮独立抽样见 profile.csv，OpenCV 单线程，每段跳过 8 帧预热再测 40 帧。该抽样不与这里的全量多线程数据混算。')
line('## 分视频对照')
table('视频 组合 帧数 平均ms P95ms FPS 漏检代理 匹配数字准确率 联合命中率',[[i,labels[k],r['frames'],*fmt(r,'run_ms run_p95_ms run_fps %miss_rate %digit_accuracy %joint_rate')] for i in ['4','7','12','14','20','22','31','35'] for k in keys for r in [stats[k,i]]])
line('## 训练与复现')
for k in ['S','Lite']:
    a=rows(k);b=min(a,key=lambda r:float(r['val']))
    line(f"- {k} 训练 {len(a)} 轮，选择第 {b['epoch']} 轮，验证损失 {float(b['val']):.5f}。")
line('- 两个检测器用原训练集 244 张、验证集 85 张。裁剪 V2.1 编码器，保留步长 4/8/16，融合宽度 24/16，静态输入 640×480 / 576×432。宽画幅等比补边，亮度与平移增强，热力图蒸馏，批量 12，最多 150 轮，耐心值 25。')
line('- TinyDigitNet 采用 48×48 灰度，四类 1/3/4/7。使用 v1 数字样本和 v31 独立训练及验证视频缓存，训练 1641、验证 290 个样本，包含自动筛选的裁剪。80 轮选第 53 轮，验证准确率 95.52%。没有可靠的无效类标签。')
line('- 运行环境为 dual/env。bench.py 用于首轮抽样，tiny.py、fit.py 负责训练，compare22.py 跑全量对照，quality.py 复核抽查与角点，report.py 汇总。复测请复制脚本到 ArmorFCN 下新的平级目录并复制三个 ONNX 和训练 CSV、baseline_hash.csv，防止复用已有 frames 文件。原四份权重通过 SHA256 一致性核验。')
(d/'评测报告.md').write_text('\n'.join(lines),encoding='utf-8')
