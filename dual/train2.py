from prep import *
import os,torch
from ultralytics import YOLO
torch.set_num_threads(7)
rng=np.random.default_rng(124)
root=Path('v2/data')
for s in ['train','val']:
 for d in ['images','labels']:(root/d/s).mkdir(parents=True,exist_ok=True)
 for i,p in enumerate(sorted(Path('v1/images',s).glob('*.jpg'))):
  a=c.imread(str(p));h,w=a.shape[:2]
  label=Path('v1/labels',s,p.stem+'.txt').read_text()
  x,y=np.array([list(map(float,l.split()[1:3])) for l in label.splitlines()]).mean(0)*[w,h]
  k=rng.choice(4,p=[.35,.35,.2,.1])
  if k==0:
   a=c.convertScaleAbs(a,alpha=rng.uniform(.32,.62))
   a=c.add(a,rng.normal(0,rng.uniform(9,19),a.shape).astype('int16'),dtype=c.CV_8U)
  elif k==1:
   Y,X=np.ogrid[:h,:w];x,y=[x,y]+rng.normal(0,33,2)
   mask=(rng.uniform(110,215)*np.exp(-((X-x)**2+(Y-y)**2)/(2*rng.uniform(55,115)**2))).astype('uint8')
   a=c.add(a,c.cvtColor(mask,c.COLOR_GRAY2BGR))
  elif k==2:a=c.convertScaleAbs(a,alpha=rng.uniform(.45,1.65))
  assert c.imwrite(str(root/'images'/s/(p.stem+'.png')),a)
  (root/'labels'/s/(p.stem+'.txt')).write_text(label)
Path('v2/data.yaml').write_text('path: '+root.resolve().as_posix()+'\ntrain: images/train\nval: images/val\nkpt_shape: [4, 2]\nnames: [red, blue]\n',encoding='utf8')
YOLO('runs/armor/weights/best.pt').train(data='v2/data.yaml',device='cpu',imgsz=640,batch=4,epochs=8,workers=0,project=os.path.abspath('v2'),name='pose',fliplr=0,flipud=0,hsv_h=0,hsv_s=.12,hsv_v=.13,mosaic=0,scale=.12,translate=.04,amp=False,plots=False,optimizer='AdamW',lr0=.00025,warmup_epochs=.5,seed=124)
