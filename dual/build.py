from prep import *
import sys
for i,p in enumerate(sorted(Path('..').glob('*/*/*/*.mp4'))):
 split='val' if i in [0,11,24,27,29,6,16,37] else 'test' if i in [20,22,12,4,14,31,7,35] else 'train'
 blue=int('蓝' in str(p));digit=p.parent.name[0]
 for d in ['images/'+split,'labels/'+split,'digits/'+split+'/'+digit]:Path(d).mkdir(parents=True,exist_ok=True)
 v=c.VideoCapture(str(p));count=0
 for j,t in enumerate(np.linspace(.035,.965,int(sys.argv[1]))):
  v.set(1,int(t*v.get(7)));ok,a=v.read()
  if not ok:continue
  a=a[680:2060,300:3540];points=[]
  for q in detect(a,blue):
   z=warp(a,q);ch=z[:,:,0 if blue else 2]
   diff=c.subtract(ch,z[:,:,2 if blue else 0])
   if (diff>85).mean()<.085 or np.percentile(ch,98)<158 or (diff[12:-12,15:-15]>80).mean()<.035:continue
   points.append(q)
  if not points:continue
  key=f'{i:02}_{j:03}';labels=[]
  for k,q in enumerate(points):
   z=warp(a,q);c.imwrite(f'digits/{split}/{digit}/{key}_{k}.jpg',z)
   q=q/[a.shape[1],a.shape[0]];lo=q.min(0);hi=q.max(0)
   labels.append(' '.join(map(str,[blue,*((lo+hi)/2),*(hi-lo),*q.flatten()])))
  c.imwrite(f'images/{split}/{key}.jpg',c.resize(a,(1620,690),interpolation=c.INTER_AREA))
  Path(f'labels/{split}/{key}.txt').write_text('\n'.join(labels));count+=1
 v.release();print(i,split,count,flush=True)
