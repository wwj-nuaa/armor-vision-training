from prep import *
import torch,os,shutil
from ultralytics import YOLO
torch.set_num_threads(4)
print(torch.cuda.get_device_name(),flush=True)
root=Path('v3/data')
rng=np.random.default_rng(310)
for s in ['train','val']:
 im=root/'images'/s;lb=root/'labels'/s
 for d in [im,lb]:d.mkdir(parents=True,exist_ok=True)
 for i,p in enumerate(sorted(Path('v1/images',s).glob('*.jpg'))):
  a=c.imread(str(p));h,w=a.shape[:2];label=Path('v1/labels',s,p.stem+'.txt').read_text()
  shutil.copyfile(p,im/p.name);(lb/(p.stem+'.txt')).write_text(label)
  shutil.copyfile(Path('v2/data/images',s,p.stem+'.png'),im/('aug'+p.stem+'.png'));(lb/('aug'+p.stem+'.txt')).write_text(label)
  if s=='val':continue
  swap=a.copy();items=[]
  for line in label.splitlines():
   team,x,y,b,d,*q=map(float,line.split());pts=np.rint(np.array(q).reshape(4,2)*[w,h]).astype('int32')
   mask=np.zeros((h,w),np.uint8);c.fillConvexPoly(mask,pts,255);mask=c.dilate(mask,np.ones((13,13),np.uint8))
   swap[mask>0]=a[mask>0,::-1];items.append(str(1-int(team))+line[1:])
  if i%2==0:
   c.imwrite(str(im/('swap'+p.name)),swap);(lb/('swap'+p.stem+'.txt')).write_text('\n'.join(items))
  if i%3==0:
   centers=np.array([list(map(float,l.split()[1:3])) for l in label.splitlines()]).mean(0)
   x,y=np.rint(centers*[w,h]).astype(int);left=x-360 if x>w/2 else x+360
   crop=a[:,:left] if x>w/2 else a[:,left:]
   if crop.shape[1]>400:
    c.imwrite(str(im/('bg'+p.name)),crop);(lb/('bg'+p.stem+'.txt')).write_text('')
Path('v3/data.yaml').write_text('path: '+root.resolve().as_posix()+'\ntrain: images/train\nval: images/val\nkpt_shape: [4, 2]\nnames: [red, blue]\n',encoding='utf8')
YOLO('v2/pose/weights/best.pt').train(data='v3/data.yaml',device=0,imgsz=640,batch=8,epochs=10,workers=0,project=os.path.abspath('v3'),name='pose',fliplr=0,flipud=0,hsv_h=0,hsv_s=.1,hsv_v=.12,mosaic=0,scale=.1,translate=.04,amp=False,plots=False,optimizer='AdamW',lr0=.00014,warmup_epochs=.5,seed=310,cls=.8)
