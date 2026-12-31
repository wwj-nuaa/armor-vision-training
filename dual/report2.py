from pathlib import Path
import csv,hashlib
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
for r in read('v2/v1hash.csv'):assert hashlib.sha256(Path(r['Path']).read_bytes()).hexdigest().upper()==r['Hash']
names=[r['条件'] for r in read('light/summary.csv')]
def load(t):
 a,b=[read(f'{d}/{t}.csv') for d in ('light','v2')]
 keys=('frame','condition','reference','team','digit') if t=='detail' else ('clip','frame','condition')
 assert len(a)==len(b)==(1160 if t=='detail' else 1920)
 assert all(all(x[k]==y[k] for k in keys) for x,y in zip(a,b))
 return a,b
def hit(r):return r['digit']==r['pred_digit'] and r['team']==r['pred_team']
def stats(rows):
 m=[r for r in rows if r['pred_digit']];n=len(rows);h=len(m);correct=sum(map(hit,m))
 return [n,n-h,h/n,sum(r['digit']!=r['pred_digit'] for r in m),sum(r['digit']==r['pred_digit'] for r in m)/max(h,1),sum(r['team']!=r['pred_team'] for r in m),sum(int(r['extra']) for r in rows),correct,correct/n]
def filt(rows,k):return [r for r in rows if int(r['condition'])==k]
def fmt(x):return f'{x:.1%}' if isinstance(x,float) else str(x)
def tab(name,head,rows):
 with open('v2/'+name+'.csv','w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([head,*rows])
 return '<table>'+''.join('<tr>'+''.join('<td>'+fmt(v)+'</td>' for v in row)+'</tr>' for row in [head,*rows])+'</table>'
ab=load('detail');summary=[];details=[];clips=[];bars=''
for k,name in enumerate(names):
 a,b=[filt(rows,k) for rows in ab];x,y=stats(a),stats(b)
 gained=sum(not hit(r) and hit(s) for r,s in zip(a,b));lost=sum(hit(r) and not hit(s) for r,s in zip(a,b))
 summary.append([name,x[-1],y[-1],f'{(y[-1]-x[-1])*100:+.1f}',gained,lost,x[1],y[1]])
 print(*map(fmt,summary[-1]),flush=True)
 for version,st in [('V1',x),('V2',y)]:details.append([name,version,*st])
 bars+=f'<div class="line"><strong>{name}</strong><div><div class="old" style="width:{x[-1]:.2%}"></div><div class="new" style="width:{y[-1]:.2%}"></div></div><span>{x[-1]:.1%} → {y[-1]:.1%}</span></div>'
 for low,high,tag in [(10,18,'2 m 俯拍'),(18,38,'3 m 平视'),(0,10,'5 m 平视')]:
  s,t=[stats([r for r in v if low<=int(r['frame'][:2])<high]) for v in [a,b]]
  clips.append([tag,name,s[0],s[-1],t[-1],s[1],t[1]])
temp=[]
for k,name in enumerate(names):
 for ver,rows in zip(['V1','V2'],load('sequence')):
  s=filt(rows,k);pairs=[(r,t) for r,t in zip(s,s[1:]) if r['clip']==t['clip']]
  temp.append([name,ver,sum(r['count']=='0' for r in s),sum(int(r['any_correct']) for r in s)/len(s),sum(r['predictions']!=t['predictions'] for r,t in pairs)/len(pairs)])
all1,all2=map(stats,ab)
print('Overall',all1,all2);print('Hard',temp[10:12],temp[-2:])
html=f'''<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>V1 与 V2 光照测试</title><style>
body{{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#16334a;max-width:1100px;margin:40px auto;padding:0 18px}}h1,h2{{line-height:1.3}}h2{{margin-top:36px}}b,small{{color:#006f66}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}td{{padding:7px;text-align:right;border-bottom:1px solid #dbe4e9}}td:first-child{{text-align:left}}tr:first-child{{background:#16334a;color:white}}tr:nth-child(even){{background:#eff6f6}}.line{{display:grid;grid-template-columns:130px 1fr 160px;gap:15px;align-items:center;padding:6px}}.old,.new{{height:10px;background:#cb8b43;margin:3px 0}}.new{{background:#00847b}}video{{width:100%}}@media print{{video{{display:none}}tr,.line{{break-inside:avoid}}}}</style>
<small>装甲板识别　 /　 YOLO11n-Pose + MobileNetV3-Small</small>
<h1>光照增强前后的识别表现</h1>
<p>原始光照下，联合正确率从 {summary[0][1]:.1%} 变为 {summary[0][2]:.1%}。局部强光下从 {summary[5][1]:.1%} 变为 {summary[5][2]:.1%}，低照度噪声下从 {summary[7][1]:.1%} 变为 {summary[7][2]:.1%}。八种条件等权平均为 <b>{all1[-1]:.1%} → {all2[-1]:.1%}</b>。</p>
<p>橙色上条为 V1，绿色下条为 V2。联合正确要求框匹配、阵营和编号全部正确，漏检计入失败。</p>
{bars}
<h2>收益与代价</h2><p>八种条件累计漏检从 108 次降至 23 次，但阵营错误从 1 次增至 10 次，未匹配预测从 50 次增至 117 次。联合正确率没有对额外预测扣分。原始光照的总分持平，具体目标中各有 4 个纠正和退步。建议在替换 V1 前人工复核未匹配预测和阵营错误。</p><p>低照度噪声下，数字分类准确率从 89.4% 降到 88.0%，两版成功匹配的目标数分别为 85 和 142。整体收益主要来自检出率提高。连续片段中无检出帧从 60 降至 0，预测组合变化率由 28.4% 增至 43.1%，持续漏检也会使变化率偏低。</p><h2>同一目标的变化</h2>
<p>每种条件均有 145 个参考目标。“纠正”表示 V1 错而 V2 对，“退步”反之。每行的变化按未舍入的正确率计算。</p>
{tab('summary',['条件','V1','V2','变化（百分点）','纠正','退步','V1 漏检','V2 漏检'],summary)}
<h2>同步对照视频</h2>
<p>左侧 V1，右侧 V2。前 24 秒展示原始、减光 60%、强光、暗场噪声，后 24 秒展示其他四种条件。每段 3 秒，标题显示素材阵营和编号。预测按横坐标排列，百分比为数字分类置信度。</p>
<video controls preload="metadata" src="V1_vs_V2.mp4"></video>
<h2>定位与分类</h2>
<p>数字准确率仅统计成功匹配的目标。错号和错阵营可同时发生。未匹配预测可能包含自动标注遗漏的装甲板。四角点用于透视矫正，本次按检测框匹配，未单独测量角点误差。</p>
{tab('metrics',['条件','版本','目标','漏检','检出率','错号','数字准确率','错阵营','未匹配预测','联合正确','联合正确率'],details)}
<h2>连续画面</h2>
<p>每种条件 240 帧。命中帧至少有一个阵营和编号符合视频目录的预测，不检查位置。相邻帧变化率统计同一视频内 232 对相邻帧中预测数量或类别组合变化的比例。真实遮挡及持续漏检都会影响该指标。</p>
{tab('stability',['条件','版本','无检出帧','命中帧比例','相邻帧变化率'],temp)}
<h2>按机位分组的联合正确率</h2>
{tab('distance',['机位','条件','目标数','V1','V2','V1 漏检','V2 漏检'],sorted(clips,key=lambda r:r[0]))}
<h2>实验方法与局限</h2>
<p>从 V1 最佳权重微调。检测网络使用 244 张训练图，固定抽取加噪、局部强光、增减亮度和原图四类变换，640 像素输入训练 8 轮。分类网络使用 365 张数字图随机增强训练 12 轮。均按增强验证集选择权重。V1 的两份权重通过 SHA-256 一致性校验。</p>
<p>沿用 V1 的 8 段测试视频和 89 个抽样帧，逐目标配对复用 V1 结果。光照变换分别为亮度乘 0.7、0.4、1.3、1.6，峰值 205、标准差 165 像素的白色高斯光斑，亮度乘 1 + 0.6 sin(πt)，以及亮度乘 0.4 后加标准差 16 的高斯噪声。使用相同的随机种子。光斑在统计帧依据参考中心定位，视频依据 V1 原始预测中心定位，两版一致。检测阈值 0.25，框 IoU 至少 0.5，按重叠率降序一对一匹配。</p>
<p>测试集未用于训练，但 V2 的增强策略参考了 V1 的测试结果。145 个自动标注目标在各条件下重复使用，合计 1160 次评估，不能视为独立样本。模拟光照不能替代新场地真实曝光验证。</p></html>'''
Path('v2/report.html').write_text(html,encoding='utf8')

