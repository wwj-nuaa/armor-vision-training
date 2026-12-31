import csv,os
from pathlib import Path
os.chdir('light')
names=['原始光照','亮度 −30%','亮度 −60%','亮度 +30%','亮度 +60%','局部强光','明暗变化','低照度噪声']
def read(name):
 with open(name+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
data=read('detail');seq=read('sequence')
def metrics(d):
 hits=[r for r in d if r['pred_digit']]
 n=len(d);h=len(hits);g=sum(r['pred_digit']==r['digit'] for r in hits);b=sum(r['pred_team']==r['team'] for r in hits)
 both=sum(r['pred_digit']==r['digit'] and r['pred_team']==r['team'] for r in hits)
 return [n,n-h,h/n,h-g,g/h if h else 0,h-b,both,both/n,sum(int(r['extra']) for r in d)]
def fmt(x):return f'{x:.1%}' if isinstance(x,float) else str(x)
rows=[];temporal=[];distance=[]
for k,name in enumerate(names):
 d=[r for r in data if int(r['condition'])==k]
 row=[name,*metrics(d)];rows.append(row);print(*map(fmt,row))
 for lo,hi,tag in [(10,18,'2 m 俯拍'),(18,38,'3 m 平视'),(0,10,'5 m 平视')]:
  distance.append([tag,*row[:1],*metrics([r for r in d if lo<=int(r['frame'][:2])<hi])])
 s=[r for r in seq if int(r['condition'])==k]
 pairs=[(a,b) for a,b in zip(s,s[1:]) if a['clip']==b['clip']]
 if pairs:temporal.append([name,len(s),sum(r['count']=='0' for r in s),sum(int(r['any_correct']) for r in s)/len(s),sum(a['predictions']!=b['predictions'] for a,b in pairs)/len(pairs)])
assert len(data)==1160 and len(seq)==1920
headers=['条件','目标数','漏检','检出率','错号','数字准确率','阵营错误','联合正确','联合正确率','未匹配预测']
def table(head,lines,file):
 with open(file+'.csv','w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([head,*lines])
 return '<table>'+''.join('<tr>'+''.join('<td>'+fmt(v)+'</td>' for v in row)+'</tr>' for row in [head,*lines])+'</table>'
base=rows[0][8];worst=min(rows,key=lambda r:r[8]);best=max(rows[1:],key=lambda r:r[8])
def correct(k):
 return {(r['frame'],r['reference']) for r in data if int(r['condition'])==k and r['digit']==r['pred_digit'] and r['team']==r['pred_team']}
baseline=correct(0)
bars=''.join(f'<div class="line"><span>{r[0]}</span><div style="background:#eef3f7"><div style="height:14px;width:{r[8]:.2%};background:{"#cb632b" if r[8]<.8 else "#147c79"}"></div></div><strong>{r[8]:.1%}</strong></div>' for r in rows)
pair=[[names[k],len(baseline & correct(k)),len(baseline-correct(k)),len(correct(k)-baseline),145-len(baseline|correct(k))] for k in range(1,8)]
html=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>双网络光照测试</title><style>
.line{{display:grid;grid-template-columns:118px 1fr 70px;gap:10px;align-items:center;margin:8px 0}}body{{max-width:1100px;margin:40px auto;padding:0 22px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#193344}}h1,h2{{line-height:1.3}}h2{{margin-top:38px}}small,a{{color:#007768}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td{{text-align:right;padding:8px 5px;border-bottom:1px solid #dee8ea}}td:first-child{{text-align:left}}tr:first-child{{background:#163747;color:white}}tr:nth-child(even){{background:#f0f6f7}}summary{{cursor:pointer}}video{{max-width:100%}}b{{color:#007768}}@media print{{video{{display:none}}tr{{break-inside:avoid}}}}</style>
<small>YOLO11n-Pose × MobileNetV3-Small　 /　 V1　 /　 配对模拟实验</small>
<h1>光照变化如何影响装甲板识别</h1>
<p>同一批 145 个参考目标，原始光照下联合正确率为 <b>{base:.1%}</b>。最低的是<b>{worst[0]}（{worst[8]:.1%}）</b>，比原始低 {(base-worst[8])*100:.1f} 个百分点。七种模拟条件中，{best[0]}的联合正确率最高（{best[8]:.1%}）。</p>
{bars}
<p><b>优先解决暗场漏检。</b>亮度降至 40% 时漏检 6 个，再加噪声后漏检 60 个，数字误判从 11 个变成 9 个，但能进入分类环节的目标也从 139 个降至 85 个。局部强光下漏检 30 个。建议优先采集真实弱光高增益、局部眩光素材，分别复测检测网络与数字网络。</p>
<h2>01　从定位到读号</h2>
<p>8 段独立测试视频，共 89 帧。每个条件使用相同的 145 个参考框。检出率按框匹配计算，数字准确率只统计匹配成功的目标。<b>联合正确率要求位置、阵营、数字全部正确，漏检也算失败。</b></p>
{table(headers,rows,'summary')}
<p>错号和阵营错误可能重叠。未匹配预测可能是误检，也可能是自动标注遗漏的真实目标。参考框来自原图自动标注，数字来自视频目录，未逐帧人工校验。此处不单独评估角点误差。</p>
<details><summary>逐目标配对分析 · 与原始条件相比，哪些结果改变了？</summary>{table(['条件','两次都对','由对变错','由错变对','两次都错'],pair,'paired')}</details>
<h2>02　连续画面中的变化</h2>
<p>每段视频取中间 3 秒，每秒 10 帧。每种条件 240 帧、232 对相邻帧。命中帧至少有一个预测与该视频阵营及编号一致，未做位置核验。变化率统计相邻帧的阵营与数字组合或数量发生变化的比例，包含真实转动、遮挡及漏检，不能单独解释为跳号。</p>
{table(['条件','帧数','无检出帧','命中帧比例','相邻帧变化率'],temporal,'stability')}
<p>下方视频按原始检测中心统一放大显示，推理在放大前完成。各格按从左到右列出预测，横线表示没有可用检测。标题标记素材真值，百分比是数字分类置信度。</p>
<video controls preload="metadata" src="comparison.mp4"></video>
<h2>03　不同机位</h2>
<p>机位和距离、编号、阵营同时变化，分组结果只描述这些素材，不能把差异单独归因于距离。</p>
{table(['机位',*headers],sorted(distance,key=lambda r:r[0]),'distance')}
<h2>04　复现实验</h2>
<p>保持两套权重不变。读取原始 4K 帧，截取 x=300–3540、y=680–2060 的训练区域，检测输入尺度 640、置信度阈值 0.25。剔除非凸或面积小于 64 平方像素的四边形，透视校正后用 96×96 灰度图分类。预测框与参考框按 IoU 从高到低一对一匹配，阈值 0.5。</p>
<p>在解码后的 8 位像素上逐通道乘 0.7、0.4、1.3、1.6 并饱和截断。局部强光为峰值增加 205、标准差 165 像素的白色高斯光斑，统计帧以参考目标平均中心定位，视频以原始预测平均中心定位。明暗变化按视频时间 t 秒乘 1 + 0.6 sin(πt)。低照度噪声为亮度乘 0.4 后逐通道加入标准差 16 的零均值高斯噪声，按帧固定随机种子。</p>
<p>模拟变换不能复现相机自动曝光、真实灯条溢光或传感器响应。样本仅来自同一场地，建议用真实逆光、弱光和曝光切换视频复核。明细文件 detail.csv、sequence.csv 的条件编号依表格顺序从 0 到 7，阵营 0 为红方，1 为蓝方。</p></html>'''
Path('report.html').write_text(html,encoding='utf8')
print(temporal)
