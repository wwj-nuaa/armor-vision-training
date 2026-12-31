from eval3 import *
from lighting import run as original
from smooth3 import Tracker
from PIL import ImageDraw,ImageFont
import subprocess
def bar(w,h,label,size,color):
 im=Image.new('RGB',(w,h),'#101b2b');d=ImageDraw.Draw(im)
 d.text((16,h//2),label,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',size),fill=color,anchor='lm')
 return np.asarray(im)[:,:,::-1].copy()
bars=[bar(800,38,n,22,'#62e9cf' if not i else '#ffffff') for i,n in enumerate(names)]
proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1600x1200','-r','10','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','v3/comparison.mp4'],stdin=subprocess.PIPE)
with open('v3/raw.csv','w',encoding='utf-8-sig',newline='') as raw, open('v3/sequence.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['clip','frame','condition','count','predictions','any_correct'])
 rw=csv.writer(raw);rw.writerow(['clip','frame','condition','count','predictions','any_correct'])
 for i in ids:
  trackers=[Tracker() for _ in range(8)]
  p=paths[i];v=c.VideoCapture(str(p));fps=v.get(5);step=round(fps/10);start=int(v.get(7)/2-15*step);v.set(1,start)
  title=bar(1600,56,f'光照对比    /    {p.parts[1].split("、")[1]}    {p.parts[1][-2:]}    {p.parts[2]} {p.parent.name}      ·      白点为四角点，R / B 为红蓝预测，百分比为数字置信度',24,'#cdf7f3')
  center=np.array([1620,780])
  for j in range(30):
   ok,a=v.read();assert ok;a=a[680:2060,300:3540];base=original(a)
   if base:center=np.mean([z[4].mean(0) for z in base],0)
   width=880 if i<10 else 1240;h=round(width*248/800)
   x=int(np.clip(center[0]-width/2,0,3240-width));y=int(np.clip(center[1]-h/2,0,1380-h));tiles=[]
   for k in range(8):
    b=alter(a,k,center,(start+j*step)/fps,10000+i*100+j);pred=run(b)
    labels=sorted(['RB'[z[1]]+z[2] for z in pred]);truth=('B' if '蓝' in str(p) else 'R')+p.parent.name[0]
    rw.writerow([i,j,k,len(pred),' '.join(labels),int(truth in labels)])
    pred=trackers[k].step(pred)
    labels=sorted(['RB'[z[1]]+z[2] for z in pred])
    w.writerow([i,j,k,len(pred),' '.join(labels),int(truth in labels)])
    tile=c.resize(b[y:y+h,x:x+width],(800,248));header=bars[k].copy()
    for m,z in enumerate(sorted(pred,key=lambda z:z[0][0])):
     pts=np.rint((z[4]-[x,y])*[800/width,248/h]).astype('int32');color=(255,185,40) if z[1] else (85,85,255)
     c.polylines(tile,[pts],True,color,2,c.LINE_AA)
     for pt in pts:c.circle(tile,pt,3,(255,255,255),-1,c.LINE_AA)
     c.putText(header,f'{"RB"[z[1]]}{z[2]} {z[3]:.0%}',(206+144*m,27),0,.69,color,2,c.LINE_AA)
    if not pred:c.putText(header,'--',(206,27),0,.7,(180,180,180),2)
    tiles.append(np.vstack([header,tile]))
   frame=np.vstack([title]+[np.hstack(tiles[jj:jj+2]) for jj in range(0,8,2)])
   proc.stdin.write(frame.tobytes())
   if j==15:c.imwrite(f'v3/clip{i}.jpg',frame)
   for _ in range(step-1):v.grab()
  v.release();f.flush();print(i,flush=True)
proc.stdin.close();assert proc.wait()==0
