import os,sys,time,csv
os.environ.update(CUDA_VISIBLE_DEVICES="",YOLO_OFFLINE="true",OMP_NUM_THREADS="8")
from predict import *
from train import BASE,DATA
sys.path.insert(0,str(BASE))
from prep import warp
from ultralytics import YOLO
from torchvision import models,transforms as T
from PIL import Image
torch.set_num_threads(8)
cv2.setNumThreads(1)
ck=torch.load(ROOT/"best.pt",map_location="cpu",weights_only=True)
f=ArmorFCN().to(memory_format=torch.channels_last).eval()
f.load_state_dict(ck["model"])
y=YOLO(BASE/"runs/armor/weights/best.pt")
d=models.mobilenet_v3_small(num_classes=4).eval()
d.load_state_dict(torch.load(BASE/"digits_best.pth",map_location="cpu",weights_only=True))
tf=T.Compose([T.Grayscale(3),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
paths=sorted((DATA/"images/test").glob("*.jpg"))
assert len(paths)==89
images=[cv2.imdecode(np.fromfile(p,np.uint8),1) for p in paths]
gt=[]
for p,a in zip(paths,images):
    assert a.shape[:2]==(690,1620)
    gt.append([(int(r[0]),r[5:].reshape(4,2)*[1620,690]) for r in np.loadtxt(DATA/"labels/test"/(p.stem+".txt"),ndmin=2)])
print("epoch",ck["epoch"],"images",len(gt),"objects",sum(map(len,gt)),flush=True)
@torch.inference_mode()
def timed(a,size):
    start=time.perf_counter()
    if not size:
        det=[(s,int(c=="blue"),np.float32(q)) for s,c,q in predict(f,a,.3)]
    else:
        r=y.predict(a,imgsz=size,conf=.25,device="cpu",verbose=False)[0]
        det=[(float(b[4]),int(b[5]),q) for b,q in zip(r.boxes.data.numpy(),r.keypoints.xy.numpy())]
    det=[v for v in det if cv2.isContourConvex(v[2]) and cv2.contourArea(v[2])>=64]
    mid=time.perf_counter()
    if size:
        for _,_,q in det:
            x=tf(Image.fromarray(cv2.cvtColor(warp(a,q),cv2.COLOR_BGR2RGB)))
            d(x[None]).softmax(1).argmax().item()
    return det,(mid-start)*1000,(time.perf_counter()-start)*1000

def iou(q,r):
    lo=np.maximum(q.min(0),r.min(0))
    hi=np.minimum(q.max(0),r.max(0))
    inter=np.maximum(hi-lo,0).prod()
    return inter/(np.ptp(q,axis=0).prod()+np.ptp(r,axis=0).prod()-inter)

def match(det,g):
    found={}
    for s,c,q in sorted(det,key=lambda z:-z[0]):
        score,j=max([(iou(q,r),j) for j,(l,r) in enumerate(g) if j not in found and c==l],default=(0,-1))
        if score>=.5:
            found[j]=np.linalg.norm(q-g[j][1],axis=1)
    return found

sizes=[0,640,960]
for k in sizes:
    for a in images[:5]: timed(a,k)
    print("warm",k,flush=True)
if "--smoke" in sys.argv: sys.exit()
found={k:{} for k in sizes}
counts=dict.fromkeys(sizes,0)
times={k:[] for k in sizes}
with open(ROOT/"frames.csv","w",newline="") as file:
    writer=csv.writer(file)
    writer.writerow(["image","model","gt","pred","tp","detect_ms","total_ms","errors_by_gt"])
    for rep in range(3):
        for i,a in enumerate(images):
            shift=(rep+i)%3
            for k in sizes[shift:]+sizes[:shift]:
                det,t,u=timed(a,k)
                times[k].append((t,u))
                if not rep:
                    m=match(det,gt[i])
                    counts[k]+=len(det)
                    found[k].update({(i,j):e for j,e in m.items()})
                else:
                    m={j:found[k][i,j] for j in range(len(gt[i])) if (i,j) in found[k]}
                writer.writerow([paths[i].name,k or "FCN",len(gt[i]),len(det),len(m),t,u,{j:v.tolist() for j,v in m.items()}])
        print("pass",rep+1,flush=True)
n=sum(map(len,gt))
for k in sizes:
    m=found[k]
    tp=len(m)
    err=np.array(list(m.values()))
    ts=np.array(times[k])
    print(k,"TP FP FN",tp,counts[k]-tp,n-tp,"P R F1",tp/max(counts[k],1),tp/n,2*tp/(counts[k]+n),
          "mean median p95 bycorner",(err.mean(),np.median(err),np.percentile(err,95),err.mean(0)) if tp else None,
          "mean median p95 ms fps",ts.mean(0),np.median(ts,0),np.percentile(ts,95,axis=0),1000/ts.mean(0))
for k in sizes[1:]:
    keys=found[0].keys() & found[k].keys()
    print("common",k,len(keys),[np.mean([found[j][i] for i in keys]) for j in (0,k)] if keys else None)
