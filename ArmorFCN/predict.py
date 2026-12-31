"""Decode one image or an already cropped ROI. Output corners use input pixel coordinates."""
import sys
from train import ArmorFCN,ROOT,W,H,cv2,np,torch,F

@torch.inference_mode()
def predict(model,image,threshold=.3):
    h,w=image.shape[:2]
    rgb=cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    x=torch.from_numpy(rgb).float()/255
    x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    p=model(x.permute(2,0,1)[None])[0]
    heat=p[0].sigmoid()
    peaks=(heat==F.max_pool2d(heat[None],3,1,1)[0]) & (heat>=threshold)
    result=[]
    for y,x in peaks.nonzero().tolist():
        v=p[:,y,x]
        center=torch.tensor([x,y])+v[1:3]
        corners=(center+4*v[3:11].reshape(4,2))*torch.tensor([4*w/W,4*h/H])
        result.append((float(heat[y,x]),["red","blue"][v[11:].argmax().item()],corners.tolist()))
    return sorted(result,reverse=True)

if __name__=="__main__":
    model=ArmorFCN()
    ck=torch.load(ROOT/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(ck["model"])
    image=cv2.imdecode(np.fromfile(sys.argv[1],np.uint8),1)
    print("epoch",ck["epoch"],"predictions",predict(model.eval(),image)[:5])
