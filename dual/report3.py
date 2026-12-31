from pathlib import Path
import csv,hashlib
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
for r in read('v3/original.csv'):assert hashlib.sha256(Path(r['Path']).read_bytes()).hexdigest().upper()==r['Hash']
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
 with open('v3/'+name+'.csv','w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([head,*rows])
 return '<table>'+''.join('<tr>'+''.join('<td>'+fmt(v)+'</td>' for v in row)+'</tr>' for row in [head,*rows])+'</table>'
ds=[*load('detail'),read('v3/detail.csv')]
ss=[*load('sequence'),read('v3/raw.csv'),read('v3/sequence.csv')]
bg=read('v3/background.csv')
assert len(bg)==712
for arrays,keys in [(ds,'frame condition reference team digit'),(ss,'clip frame condition')]:
 for a in arrays[1:]:assert [[z[k] for k in keys.split()] for z in a]==[[z[k] for k in keys.split()] for z in arrays[0]]
versions=['V1','V2','V3'];labels=['V1','V2','V3 逐帧','V3 平滑']
def stability(s):
 pairs=[(a,b) for a,b in zip(s,s[1:]) if a['clip']==b['clip'] and a['condition']==b['condition']]
 if len(s)>240:
  return [sum(n) for n in zip(*[stability(filt(s,k))[:2] for k in range(8)])]+[sum(stability(filt(s,k))[j] for k in range(8))/8 for j in [2,3]]
 assert len(pairs)==232
 return [sum(z['count']=='0' for z in s),sum(a['predictions']!=b['predictions'] for a,b in pairs),sum(int(z['any_correct']) for z in s)/240,sum(a['predictions']!=b['predictions'] for a,b in pairs)/232]
summary=[];details=[];tem=[];dist=[];bars=''
for k,name in enumerate(names):
 rows=[filt(d,k) for d in ds];st=[stats(d) for d in rows]
 summary.append([name,*[q[-1] for q in st],f'{100*(st[2][-1]-st[1][-1]):+.1f}',*[q[5] for q in st]])
 print(*map(fmt,summary[-1]))
 for v,q in zip(versions,st):details.append([name,v,*q])
 for v,d in zip(labels,ss):tem.append([name,v,*stability(filt(d,k))])
 for lo,hi,tag in [(10,18,'2 m 俯拍'),(18,38,'3 m 平视'),(0,10,'5 m 平视')]:
  dist.append([tag,name,*[stats([r for r in d if lo<=int(r['frame'][:2])<hi])[-1] for d in rows]])
totals=[stats(d) for d in ds];sums=[[v,*stability(s)] for v,s in zip(labels,ss)]
overview=[[v,q[1],q[5],q[6],sum(int(b[v])>0 for b in bg),q[-1]] for v,q in zip(versions,totals)]
print(overview);print(sums);print(totals)
for i,t in enumerate(totals,1):assert len(list(Path('v3/audit'+str(i)).glob('*.jpg')))==t[6]
for i,(v,empty,changes,hitpct,ratio) in enumerate(sums):
 bars+=f'<div class="line"><b>{v}</b><div><div style="height:14px;width:{ratio*2:.2%};background:{["#8598b2","#d5833d","#65b5aa","#006b63"][i]}"></div></div><strong>{ratio:.1%}</strong></div>'
html=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>装甲板识别 V1 / V2 / V3</title><style>
body{{max-width:1100px;margin:42px auto;padding:0 20px;color:#193448;font:16px/1.72 "Microsoft YaHei",sans-serif}}h1,h2{{line-height:1.3}}h2{{margin-top:36px}}small,a,b{{color:#006a67}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td{{padding:7px;text-align:right;border-bottom:1px solid #d8e1eb}}td:first-child{{text-align:left}}tr:first-child{{background:#153347;color:white}}tr:nth-child(even){{background:#eff6f6}}.line{{display:grid;grid-template-columns:112px 1fr 72px;gap:12px;align-items:center}}.line>div{{background:#f0f4f6}}video{{width:100%}}summary{{cursor:pointer}}@media print{{video{{display:none}}tr{{break-inside:avoid}}}}</style>
<small>装甲板识别　 /　 RTX 5060 Laptop GPU　 /　 8 种模拟光照</small>
<h1>阵营判定、误检与连续识别对比</h1>
<p>相同的 89 帧、145 个参考目标在八种条件下共评估 1160 次。联合正确率要求框匹配、阵营和数字全部正确。漏检按失败计算，额外框不扣分。下表逐帧测试不使用时间信息。</p>
{tab('overview',['版本','漏检','错阵营','未匹配预测','背景触发帧 / 712','联合正确率'],overview)}
<p>NOTE3</p>
<h2>同步视频</h2><video controls preload="metadata" src="V1_V2_V3.mp4"></video>
<p>从左到右为 V1、V2、V3，前 24 秒展示原始光照、减光 60%、局部强光、暗场噪声，后 24 秒展示其他四种条件。各段 3 秒。R 和 B 代表阵营，数字后的百分比是分类置信度。V3 列使用平滑后的概率。画面按 V1 的中心放大，个别预测可能在展示范围之外。</p>
<h2>连续识别稳定性</h2>
<p>各版本均为 1920 帧，比较同一光照和视频内 1856 对相邻帧。下图为预测组合变化率，横轴从 0 到 50%。</p>{bars}
{tab('temporal_total',['版本','无检出帧','组合变化次数','命中帧比例','变化率'],sums)}
<p>命中表示至少有一个预测符合视频目录的阵营和编号，未核验位置。组合变化包含数量、编号或阵营变化，受遮挡、真实转向和连续漏检影响。对照 V3 逐帧与平滑两行可以单独观察后处理影响。</p>
<h2>八种光照下的联合正确率</h2>
{tab('summary',['光照','V1','V2','V3','较 V2（百分点）','V1 错阵营','V2 错阵营','V3 错阵营'],summary)}
<h2>误检复核</h2>
<p>将未匹配预测投回原图，绿线表示模型输出轮廓。未匹配可能来自自动标注遗漏、重复框或定位偏差，不能直接计为背景误检。另从每帧远离标注中心的一侧截取宽 480 像素的背景，加灰色边缘，再施加八种光照。背景重复度较高，不能代表所有负样本。</p>
<p><a href="a1.jpg">V1 未匹配框</a>　<a href="a2.jpg">V2 未匹配框</a>　<a href="a3.jpg">V3 未匹配框</a>　<a href="backgrounds.jpg">背景样本</a></p>
<h2>逐项统计</h2>
{tab('metrics',['光照','版本','目标','漏检','检出率','错号','数字准确率','错阵营','未匹配','联合正确','联合正确率'],details)}
<p>数字准确率仅统计匹配成功的目标。错号、错阵营可能重叠。</p>
<details><summary>按光照查看稳定性</summary>{tab('stability',['光照','版本','无检出帧','变化次数','命中帧比例','变化率'],tem)}</details>
<details><summary>按机位查看联合正确率</summary>{tab('distance',['机位','光照','V1','V2','V3'],sorted(dist,key=lambda x:x[0]))}</details>
<h2>方法与限制</h2>
<p>用 GPU 从 V2 微调检测网络 10 轮，加入原图、光照增强、局部红蓝互换和背景裁剪。数字网络采用噪声一致性损失，比较两次训练的增强验证集表现，选择固定批归一化统计量的第 2 轮。V1、V2 权重已通过训练前 SHA-256 核验。V2 数字权重曾被覆盖，由原训练脚本重建后校验一致。</p>
<p>沿用 V1、V2 历史测试结果，逐条核对帧号和条件。CPU 推理尺度 640，检测阈值 0.25，框按 IoU ≥ 0.5 一对一匹配。V3 增加四边形形状、颜色强度筛选及红蓝通道校验。连续视频按位置、大小和阵营关联，最多融合当前及前三次观测的数字概率，首次低置信度检测需复现后显示，漏检时不补框。没有用测试目录标签修正预测。</p>
<p>亮度分别乘 0.7、0.4、1.3、1.6，局部强光峰值 205、标准差 165 像素，动态增益 1 + 0.6 sin(πt)，暗场噪声为亮度乘 0.4 后加入标准差 16 的高斯噪声。沿用相同随机种子、帧和光斑中心。数据来自同一场地，测试集已用于历次方案比较，参考框为自动生成，不能替代新场地人工标注测试。</p></html>'''
note=Path('v3/note.txt')
Path('v3/report.html').write_text(html.replace('NOTE3',note.read_text(encoding='utf8') if note.exists() else ''),encoding='utf8')
