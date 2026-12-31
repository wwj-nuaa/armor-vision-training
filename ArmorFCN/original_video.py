from video_data import *
os.environ['YOLO_OFFLINE']='true'
os.environ['OMP_NUM_THREADS']='8'
import torch
from ultralytics import YOLO
from torchvision import models,transforms as T
from PIL import Image
torch.set_num_threads(8)
class Original:
    def __init__(self,device):
        self.device=device
        self.y=YOLO(base/'runs/armor/weights/best.pt')
        self.d=models.mobilenet_v3_small(num_classes=4)
        self.d.load_state_dict(torch.load(base/'digits_best.pth',map_location='cpu',weights_only=True))
        self.d.eval().to(device)
        self.tf=T.Compose([T.Grayscale(3),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    @torch.inference_mode()
    def __call__(self,a,b=None):
        r=self.y.predict(a,imgsz=640,device=self.device,verbose=False,conf=.25)[0]
        out=[]
        for box,q in zip(r.boxes.data.cpu().numpy(),r.keypoints.xy.cpu().numpy()):
            if not cv2.isContourConvex(q) or cv2.contourArea(q)<64: continue
            x=self.tf(Image.fromarray(cv2.cvtColor(warp(a,q),cv2.COLOR_BGR2RGB)))
            prob=self.d(x[None].to(self.device)).softmax(1)
            out.append([int(box[5]),q.tolist(),int('1347'[prob.argmax().item()])])
        return out
if __name__=='__main__':run('original_'+sys.argv[1],Original(sys.argv[1]))
