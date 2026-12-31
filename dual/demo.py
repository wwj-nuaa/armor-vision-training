from infer import *
import subprocess,numpy as np
torch.set_num_threads(5)
paths=sorted(Path('..').glob('*/*/*/*.mp4'))
dest=Path('results');dest.mkdir(exist_ok=True)
def writer(path,fps):
 return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r',str(fps),'-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
def text(a,s,x,y,size=.6):
 c.putText(a,s,(x,y),0,size,(255,255,255),1,c.LINE_AA)
@torch.inference_mode()
def render(a,i):
 roi=a[680:2060,300:3540]
 r=model.predict(roi,imgsz=640,conf=.25,verbose=False)[0]
 out=c.resize(a,(1280,720))
 title=['5 m   LEVEL','2 m   HIGH ANGLE','3 m   LEVEL'][0 if i<10 else 1 if i<18 else 2]
 c.rectangle(out,(0,0),(1280,44),(27,23,19),-1)
 text(out,f'CLIP  {i+1:02}    /    {title}',21,29,.65)
 text(out,'TEAM   #DIGIT    /    DIGIT CONFIDENCE',843,28,.56)
 used=[]
 if len(r.boxes):
  for box,q in zip(r.boxes,r.keypoints.xy.cpu().numpy()):
   if not c.isContourConvex(q) or c.contourArea(q)<64:continue
   crop=warp(roi,q)
   prob=net(transform(Image.fromarray(c.cvtColor(crop,c.COLOR_BGR2RGB)))[None]).softmax(1)[0]
   blue=int(box.cls.item());color=(255,167,20) if blue else (62,65,255)
   pts=np.rint((q+[300,680])/3).astype('int32')
   c.polylines(out,[pts],True,color,2,c.LINE_AA)
   for pt in pts:c.circle(out,pt,3,(255,255,255),-1,c.LINE_AA)
   mid=int(pts[:,0].mean());top=int(pts[:,1].min())
   x=max(3,min(1090,mid-89));y=top-24
   while any(abs(x-u)<185 and abs(y-v)<37 for u,v in used):y-=39
   used.append((x,y))
   c.line(out,(mid,y),(mid,top),color,2)
   c.rectangle(out,(x,y-33),(x+179,y),(28,23,18),-1)
   c.rectangle(out,(x,y-33),(x+5,y),color,-1)
   text(out,f'{r.names[blue].upper()}  #{"1347"[int(prob.argmax())]}   {float(prob.max()):.0%}',x+12,y-10,.62)
 return out
def clip(i,w,short):
 v=c.VideoCapture(str(paths[i]));fps=v.get(5);n=int(v.get(7));step=round(fps/15)
 if short:v.set(1,max(0,int(n/2-2*fps)));n=min(n,60*step)
 count=0
 for k in range(n):
  if not v.grab():break
  if k%step:continue
  ok,a=v.retrieve()
  if not ok:break
  frame=render(a,i);w.stdin.write(frame.tobytes());count+=1
  if short and count==20:c.imwrite(str(dest/f'sample{i}.jpg'),frame)
 v.release();print(i,count,flush=True);assert count>0
def finish(w):
 w.stdin.close();assert w.wait()==0
if __name__=='__main__':
 if 'all' in sys.argv:
  for i,p in enumerate(paths):
   path=dest/f'{i+1:02}_{p.parts[1][:6]}_{p.parts[2]}_{p.parts[3]}_{p.name}'
   if path.exists():continue
   tmp=dest/'processing.mp4';v=c.VideoCapture(str(p));fps=v.get(5);v.release();w=writer(tmp,fps/round(fps/15));clip(i,w,False);finish(w);tmp.replace(path)
 else:
  w=writer(dest/'preview.mp4',15)
  for i in [12,14,22,31,4,7,20,35]:clip(i,w,True)
  finish(w)
