from eval3 import *
from smooth3 import Tracker
import json,datetime
import subprocess,numpy as np
torch.set_num_threads(5)
paths=sorted(Path('..').glob('*/*/*/*.mp4'))
dest=Path('results_V3_smooth');dest.mkdir(exist_ok=True)
def writer(path,fps):
 return subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r',str(fps),'-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
def text(a,s,x,y,size=.6):
 c.putText(a,s,(x,y),0,size,(255,255,255),1,c.LINE_AA)
@torch.inference_mode()
def render(a,i,items):
 roi=a[680:2060,300:3540]

 out=c.resize(a,(1280,720))
 title=['5 m   LEVEL','2 m   HIGH ANGLE','3 m   LEVEL'][0 if i<10 else 1 if i<18 else 2]
 c.rectangle(out,(0,0),(1280,44),(27,23,19),-1)
 text(out,f'V3   /   SMOOTH ON      CLIP  {i+1:02}    /    {title}',21,29,.65)
 text(out,'TEAM   #DIGIT    /    DIGIT CONFIDENCE',815,28,.56)
 used=[]
 if items:
  for _,blue,digit,score,q in items:
   color=(255,167,20) if blue else (62,65,255)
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
   text(out,f'{model.names[blue].upper()}  #{digit}   {score:.0%}',x+12,y-10,.62)
 return out
def classify(a,r):
 out=[]
 if len(r.boxes):
  for box,q in zip(r.boxes,r.keypoints.xy.cpu().numpy()):
   if not c.isContourConvex(q) or c.contourArea(q)<64:continue
   crop=warp(a,q)
   # Reject weak geometric or chromatic evidence; use signed red/blue contrast.
   span=np.ptp(q,axis=0);ratio=span[0]/max(1,span[1])
   if not .32<ratio<1.65 or c.contourArea(q)<.39*span.prod():continue
   d=c.GaussianBlur(crop,(5,5),0).astype('float32')
   red,blue=[np.percentile(np.maximum(0,d[:,:,i]-d[:,:,2-i]),85) for i in [2,0]]
   if max(red,blue)<13 or (float(box.conf.item())<.44 and max(red,blue)<38):continue
   team=int(blue>red) if abs(red-blue)>12 else int(box.cls.item())
   prob=net(transform(Image.fromarray(c.cvtColor(crop,c.COLOR_BGR2RGB)))[None]).softmax(1)[0]
   out.append((box.xyxy[0].numpy(),team,'1347'[int(prob.argmax())],float(prob.max()),q,float(box.conf.item()),prob.numpy()))
 return out
def info(p):
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=duration,nb_frames,width,height,codec_name','-of','json',str(p)]))['streams'][0]
@torch.inference_mode()
def export(i,p):
 src=info(p);n=int(src['nb_frames']);duration=float(src['duration']);step=round(n/duration/15);expected=(n+step-1)//step
 target=dest/f'{i+1:02}_V3_{p.parts[1][:6]}_{p.parts[2]}_{p.parts[3]}_{p.name}'
 if target.exists():
  assert int(info(target)['nb_frames'])==expected
  return
 tmp=dest/f'.tmp_{i}_{datetime.datetime.now():%H%M%S}.mp4'
 dec=subprocess.Popen(['ffmpeg','-loglevel','error','-xerror','-hwaccel','cuda','-i',str(p),'-vf',f'select=not(mod(n\\,{step}))'.replace('\\',chr(92)),'-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','-'],stdout=subprocess.PIPE)
 enc=writer(tmp,expected/duration);tracker=Tracker();count=hits=0
 try:
  while count<expected:
   batch=[]
   for _ in range(min(8,expected-count)):
    raw=dec.stdout.read(3840*2160*3)
    assert len(raw)==3840*2160*3,(i,count,len(raw))
    batch.append(np.frombuffer(raw,np.uint8).reshape(2160,3840,3))
   rois=[a[680:2060,300:3540] for a in batch]
   rr=model.predict(rois,imgsz=640,device=0,conf=.25,verbose=False,rect=True)
   for a,roi,r in zip(batch,rois,rr):
    items=tracker.step(classify(roi,r.cpu()))
    enc.stdin.write(render(a,i,items).tobytes())
    count+=1;hits+=bool(items)
  assert not dec.stdout.read(1) and dec.wait()==0
 finally:
  dec.stdout.close();enc.stdin.close();status=enc.wait()
 assert status==0 and count==expected
 meta=info(tmp);assert int(meta['nb_frames'])==count and abs(float(meta['duration'])-duration)<.02
 tmp.rename(target);print(i+1,count,hits,target,flush=True)
if __name__=='__main__':
 assert len(paths)==38 and torch.cuda.is_available()
 print(torch.cuda.get_device_name(),paths[0],flush=True)
 for i,p in enumerate(paths):export(i,p)
