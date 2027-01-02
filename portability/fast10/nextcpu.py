from fast10.runtime import Fast,Engine,core,root,here,cv2,np,lib,Temporal
from p95.bind import path,native,validate
keys=['Dual1','Dual2','Dual3','V2ORT','V21','V3B','V31','V32']
grid=np.load(path/'grid.npy')
class CPU(Engine):
 def __init__(self,file,n=8):
  cfg={'INFERENCE_NUM_THREADS':n,'NUM_STREAMS':1,'INFERENCE_PRECISION_HINT':'f32','ENABLE_CPU_PINNING':True}
  self.net=core.compile_model(str(file) if isinstance(file,type(path)) else file,'CPU',cfg)
  self.req=self.net.create_infer_request()
 def multi(self,x):
  self.req.infer([x],share_inputs=True,share_outputs=True)
  return [self.req.get_output_tensor(i).data for i in range(len(self.net.outputs))]
class Model(Fast):
 def __init__(self,name,n=8,threads=8):
  if name not in keys:raise ValueError(name)
  self.name=name;self.threads=threads;self.reset(60)
  if name.startswith('Dual'):
   self.det=CPU(here/(name+'_pose.onnx'),n)
   self.cls=CPU(here/(name+'_digits.onnx'),4)
  else:
   self.x=np.empty((1,3,416,960),'f')
   self.mode=0
   self.det=CPU(path/'det3.onnx' if name=='V3B' else root/'armor.onnx',n)
   if name.startswith('V3'):
    self.cls=CPU(path/('digit'+('3' if name=='V3B' else name[1:])+'.onnx'),2)
    self.tiles=np.zeros((3,1,40,40),'f')
    self.detail=np.zeros((3,3,52,52),'f')
    self.lateral=np.zeros((3,24,13,13),'f')
   else:self.cls=CPU(root/'digit.onnx',4)
 def local(self,cells,maps):
  coords=[]
  for j,(y,x) in enumerate(cells):
   u=max(0,min(227,x-6));v=max(0,min(91,y-6))
   self.detail[j]=self.x[0,:,4*v:4*v+52,4*u:4*u+52]
   for i,feat in enumerate(maps):
    ys=(v+np.arange(13))//(1<<i)
    xs=(u+np.arange(13))//(1<<i)
    self.lateral[j,8*i:8*i+8]=feat[0][:,ys[:,None],xs]
   coords.append((y-v,x-u))
  z=self.cls(self.detail,self.lateral)
  return [z[j,:,y,x].copy() for j,(y,x) in enumerate(coords)]
 def __call__(self,a):
  if not self.name.startswith('V3'):return super().__call__(a)
  validate(a)
  lib.area(a.ctypes.data,a.strides[0],self.x.ctypes.data,0,self.threads)
  raw,*maps=self.det.multi(self.x)
  p=raw[0];heat=p[0]
  ys,xs=np.where((heat>=-.84729786)&(heat==cv2.dilate(heat,None)))
  rows=[];zs=[];cells=[];corners=[]
  for j in np.argsort(-heat[ys,xs])[:64 if maps else 16]:
   y,x=int(ys[j]),int(xs[j]);v=p[:,y,x]
   q=(np.float32([x,y])+v[1:3]+4*v[3:11].reshape(4,2))*np.float32([3240/240,1380/104])
   if not cv2.isContourConvex(q) or cv2.contourArea(q)<64:continue
   cells.append((y,x));corners.append(q)
   rows.append([int(v[11:13].argmax()),q.tolist()])
  for j in range(0,len(rows),3):
   if maps:zs.extend(self.local(cells[j:j+3],maps))
   else:
    q=np.stack(corners[j:j+3])
    native.tiles(a.ctypes.data,a.strides[0],grid.ctypes.data,q.ctypes.data,len(q),int(self.name=='V32'),self.tiles.ctypes.data)
    zs.extend(self.cls(self.tiles)[:len(q)].copy())
  for r,z in zip(rows,zs):r.append(int('1347'[z.argmax()]))
  return self.tracker.update(rows,zs)

import os
from fast10.runtime import lut
class Fixed:
 def __init__(self,file):
  model=core.read_model(str(file))
  model.reshape([2,3,96,96])
  self.net=CPU(model,3)
  self.buf=np.zeros((2,3,96,96),'f')
 def __call__(self,x):
  if len(x)==2:return self.net(x)
  if len(x)>2:return np.concatenate([self(v).copy() for v in np.split(x,range(2,len(x),2))])
  self.buf[0]=x[0]
  return self.net(self.buf)[:1]
class Next(Model):
 def __init__(self,name,n=8):
  super().__init__(name,n,6)
  if not name.startswith('V3'):
   self.cls=Fixed(here/(name+'_digits.onnx') if name.startswith('Dual') else root/'digit.onnx')
