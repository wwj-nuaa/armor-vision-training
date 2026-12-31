from prep import *
from torchvision import models,transforms as T
from PIL import Image
from ultralytics import YOLO
import torch,sys
model=YOLO('runs/armor/weights/best.pt')
net=models.mobilenet_v3_small(num_classes=4)
net.load_state_dict(torch.load('digits_best.pth',map_location='cpu',weights_only=True))
net.eval()
transform=T.Compose([T.Grayscale(3),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
@torch.inference_mode()
def predict(frame):
 h,w=frame.shape[:2]
 roi=frame[round(h*680/2160):round(h*2060/2160),round(w*300/3840):round(w*3540/3840)]
 result=model.predict(roi,imgsz=640,conf=.25,verbose=False)[0]
 if len(result.boxes):
  for box,q in zip(result.boxes,result.keypoints.xy.cpu().numpy()):
   if not c.isContourConvex(q) or c.contourArea(q)<64:continue
   crop=warp(roi,q)
   x=transform(Image.fromarray(c.cvtColor(crop,c.COLOR_BGR2RGB)))
   prob=net(x[None]).softmax(1)[0]
   label=f'{result.names[int(box.cls.item())]} {"1347"[int(prob.argmax())]} {prob.max():.2f}'
   c.polylines(roi,[q.astype('int32')],True,(0,255,0),3)
   c.putText(roi,label,tuple(q[0].astype(int)-(0,10)),0,.8,(0,255,0),2)
 return frame
if __name__=='__main__':
 cap=c.VideoCapture(sys.argv[1]);assert cap.isOpened()
 out=c.VideoWriter(sys.argv[2],c.VideoWriter_fourcc(*'mp4v'),cap.get(5),(int(cap.get(3)),int(cap.get(4))))
 assert out.isOpened()
 while True:
  ok,a=cap.read()
  if not ok:break
  out.write(predict(a))
 out.release();cap.release()
