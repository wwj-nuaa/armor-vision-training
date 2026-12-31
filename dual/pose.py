import os
os.environ['YOLO_OFFLINE']='true'
os.environ['OMP_NUM_THREADS']='6'
import torch
from ultralytics import YOLO
torch.set_num_threads(6)
gpu=torch.cuda.is_available()
YOLO('yolo11n-pose.pt').train(data='armor.yaml',device=0 if gpu else 'cpu',imgsz=960 if gpu else 640,batch=4,epochs=30,workers=0,project=os.path.abspath('runs'),name='armor',fliplr=0,flipud=0,hsv_h=0,mosaic=.15,scale=.2,amp=False,plots=False,patience=10)
from pathlib import Path
best=Path('runs/armor/weights/best.pt')
if best.exists():
 YOLO(str(best)).val(data='armor.yaml',split='test',imgsz=960 if gpu else 640,batch=4,workers=0,device=0 if gpu else 'cpu',plots=False)
