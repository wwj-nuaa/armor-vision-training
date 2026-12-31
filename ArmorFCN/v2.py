"""CPU inference on BGR ROI images. Use full_frame=True for source camera frames."""
import os,sys,json
os.environ["CUDA_VISIBLE_DEVICES"]=""
from train import BASE,ROOT,torch,cv2,np,ArmorFCN
from predict import predict
from torchvision import models,transforms as T
from PIL import Image
sys.path.insert(0,str(BASE))
from prep import warp
cv2.setNumThreads(1)

class Digits:
    def __init__(self):
        self.net=models.mobilenet_v3_small(num_classes=4).eval()
        self.net.load_state_dict(torch.load(BASE/"digits_best.pth",map_location="cpu",weights_only=True))
        self.tf=T.Compose([T.Grayscale(3),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])

    @torch.inference_mode()
    def classify(self,a,det):
        output=[]
        for score,color,q in det:
            crop=warp(a,q)
            x=self.tf(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)))
            prob=self.net(x[None]).softmax(1)[0]
            idx=prob.argmax().item()
            output.append(dict(score=score,color=["red","blue"][color],corners=q.tolist(),
                               digit="1347"[idx],digit_score=prob[idx].item()))
        return output

def valid(det):
    return [v for v in det if cv2.isContourConvex(v[2]) and cv2.contourArea(v[2])>=64]

class ArmorV2:
    def __init__(self):
        ck=torch.load(ROOT/"best.pt",map_location="cpu",weights_only=True)
        self.model=ArmorFCN().to(memory_format=torch.channels_last).eval()
        self.model.load_state_dict(ck["model"])
        self.digits=Digits()

    @torch.inference_mode()
    def __call__(self,a,full_frame=False):
        if full_frame:
            h,w=a.shape[:2]
            x,y=round(w*300/3840),round(h*680/2160)
            a=a[y:round(h*2060/2160),x:round(w*3540/3840)]
        det=valid([(s,int(c=="blue"),np.float32(q)) for s,c,q in predict(self.model,a,.30)])
        result=self.digits.classify(a,det)
        if full_frame:
            for row in result:
                row["corners"]=(np.array(row["corners"])+[x,y]).tolist()
        return result

if __name__=="__main__":
    a=cv2.imdecode(np.fromfile(sys.argv[1],np.uint8),1)
    print(json.dumps(ArmorV2()(a,"--full-frame" in sys.argv)))
