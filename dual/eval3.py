from infer import *
model=YOLO('v3/pose/weights/best.pt')
net=models.mobilenet_v3_small(num_classes=4)
net.load_state_dict(torch.load('v3/digits.pth',map_location='cpu',weights_only=True))
net.eval()
import csv,math
torch.set_num_threads(5)
paths=sorted(Path('..').glob('*/*/*/*.mp4'))
ids=[12,14,22,31,4,7,20,35]
names=['原始光照','亮度 −30%','亮度 −60%','亮度 +30%','亮度 +60%','局部强光','明暗变化','低照度噪声']
def alter(a,k,center,t,seed):
 if k==0:return a
 if k==5:
  b=a.copy();x,y=map(int,center);l=max(0,x-500);u=max(0,y-500);z=b[u:y+500,l:x+500]
  Y,X=np.ogrid[u:u+len(z),l:l+z.shape[1]]
  v=(205*np.exp(-((X-x)**2+(Y-y)**2)/(2*165**2))).astype('uint8')
  c.add(z,c.cvtColor(v,c.COLOR_GRAY2BGR),dst=z);return b
 gain=[1,.7,.4,1.3,1.6,1,1+.6*math.sin(math.pi*t),.4][k]
 b=c.convertScaleAbs(a,alpha=gain)
 if k==7:
  c.setRNGSeed(seed);noise=np.empty(a.shape,np.int16);c.randn(noise,(0,)*3,(16,)*3);b=c.add(b,noise,dtype=c.CV_8U)
 return b
@torch.inference_mode()
def run(a):
 r=model.predict(a,imgsz=640,conf=.25,verbose=False)[0];out=[]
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
def iou(a,b):
 s=lambda x:np.prod(np.maximum(0,x[2:]-x[:2]))
 v=s(np.r_[np.maximum(a[:2],b[:2]),np.minimum(a[2:],b[2:])])
 return v/(s(a)+s(b)-v+1e-8)
if __name__=='__main__':
 folder=Path('v3/audit3')
 folder.mkdir(exist_ok=True)
 with open('v3/detail.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['frame','condition','reference','team','digit','pred_team','pred_digit','confidence','iou','extra'])
  for i in ids:
   p=paths[i];v=c.VideoCapture(str(p));fps=v.get(5)
   for j,t in enumerate(np.linspace(.035,.965,12)):
    key=f'{i:02}_{j:03}';file=Path('v1/labels/test',key+'.txt')
    if not file.exists():continue
    n=int(t*v.get(7));v.set(1,n);ok,a=v.read();assert ok;a=a[680:2060,300:3540]
    refs=[]
    for line in file.read_text().splitlines():
     team,x,y,b,h,*_=map(float,line.split());refs.append(np.array([x-b/2,y-h/2,x+b/2,y+h/2])*[3240,1380,3240,1380])
    center=np.mean(np.array(refs).reshape(-1,2),0)
    for k in range(8):
     pred=run(alter(a,k,center,n/fps,i*100+j));matches={};used=set()
     for score,r,d in sorted(((iou(ref,z[0]),r,d) for r,ref in enumerate(refs) for d,z in enumerate(pred)),reverse=True):
      if score>=.5 and r not in matches and d not in used:matches[r]=(d,score);used.add(d)
     for idx,z in enumerate(pred):
      if idx in used:continue
      x,y,x1,y1=z[0].astype(int);pad=int(max(x1-x,y1-y)*.35)
      crop=a[max(0,y-pad):y1+pad,max(0,x-pad):x1+pad].copy()
      c.polylines(crop,[(z[4]-[max(0,x-pad),max(0,y-pad)]).astype('int32')],True,(0,255,0),1)
      c.imwrite(str(folder/f'{key}_{k}_{idx}.jpg'),c.resize(crop,(96,96)))
     for r in range(len(refs)):
      d,score=matches.get(r,(-1,0));w.writerow([key,k,r,int(team),p.parent.name[0],*(pred[d][1:4] if d>=0 else ['','','']),score,len(pred)-len(used) if r==0 else 0])
   v.release();f.flush();print(i,flush=True)

