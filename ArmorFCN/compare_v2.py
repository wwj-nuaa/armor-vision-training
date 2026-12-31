import os,time,csv
os.environ["OMP_NUM_THREADS"]="8"
os.environ["YOLO_OFFLINE"]="true"
from v2 import ArmorV2,valid,torch,cv2,np,BASE,ROOT
from train import DATA
from ultralytics import YOLO
torch.set_num_threads(8)
f=ArmorV2()
y=YOLO(BASE/"runs/armor/weights/best.pt")
paths=sorted((DATA/"images/test").glob("*.jpg"))
images=[cv2.imdecode(np.fromfile(p,np.uint8),1) for p in paths]
gt={}
for i,p in enumerate(paths):
    old=(BASE/"labels/test"/(p.stem+".txt")).read_text().splitlines()
    for j,line in enumerate((DATA/"labels/test"/(p.stem+".txt")).read_text().splitlines()):
        assert old.count(line)==1
        crop,=(BASE/"digits/test").glob(f"*/{p.stem}_{old.index(line)}.jpg")
        r=np.fromstring(line,sep=" ")
        gt[i,j]=(int(r[0]),r[5:].reshape(4,2)*[1620,690],crop.parent.name,(DATA/crop.relative_to(BASE)).exists())
assert len(paths)==89 and len(gt)==145 and sum(r[3] for r in gt.values())==140

@torch.inference_mode()
def infer(a,k):
    if not k: return f(a)
    r=y.predict(a,imgsz=k,conf=.25,device="cpu",verbose=False)[0]
    det=valid([(float(b[4]),int(b[5]),q) for b,q in zip(r.boxes.data.numpy(),r.keypoints.xy.numpy())])
    return f.digits.classify(a,det)

def iou(q,r):
    lo=np.maximum(q.min(0),r.min(0))
    hi=np.minimum(q.max(0),r.max(0))
    inter=np.maximum(hi-lo,0).prod()
    return inter/(np.ptp(q,axis=0).prod()+np.ptp(r,axis=0).prod()-inter)

sizes=[0,640,960]
for k in sizes:
    for a in images[:5]: infer(a,k)
    print("warm",k,flush=True)
times={k:[] for k in sizes}
pred={k:{} for k in sizes}
with open(ROOT/"v2_times.csv","w",newline="") as file:
    w=csv.writer(file)
    w.writerow(["pass","image","model","ms"])
    for rep in range(3):
        for i,a in enumerate(images):
            shift=(rep+i)%3
            for k in sizes[shift:]+sizes[:shift]:
                start=time.perf_counter()
                out=infer(a,k)
                ms=(time.perf_counter()-start)*1000
                times[k].append(ms)
                w.writerow([rep+1,paths[i].name,k or "FCN-V2",ms])
                if rep==0: pred[k][i]=out
                else: assert out==pred[k][i]
        print("pass",rep+1,flush=True)
found={k:{} for k in sizes}
for k in sizes:
    for i,rows in pred[k].items():
        for row in sorted(rows,key=lambda r:-r["score"]):
            q=np.array(row["corners"])
            score,key=max([(iou(q,r),key) for key,(c,r,_,_) in gt.items() if key[0]==i and key not in found[k] and c==int(row["color"]=="blue")],default=(0,None))
            if score>=.5:
                found[k][key]=(row["digit"],np.linalg.norm(q-gt[key][1],axis=1))
common=set.intersection(*(set(v) for v in found.values()))
with open(ROOT/"v2_targets.csv","w",newline="") as file:
    w=csv.writer(file)
    w.writerow(["image","target","digit","clean","model","prediction","mean_px"])
    for (i,j),(_,_,digit,clean) in gt.items():
        for k in sizes:
            v=found[k].get((i,j))
            w.writerow([paths[i].name,j,digit,clean,k or "FCN-V2",v[0] if v else "",v[1].mean() if v else ""])
with open(ROOT/"v2_summary.csv","w",newline="") as file:
    w=csv.writer(file)
    w.writerow("model TP FP FN precision recall F1 mean_px p95_px digit_ok digit_acc joint_recall clean_tp clean_ok common_n common_ok common_px ms p95_ms fps".split())
    for k,m in found.items():
        t=len(m)
        n=sum(map(len,pred[k].values()))
        err=np.array([v[1] for v in m.values()])
        clean=[key for key in m if gt[key][3]]
        def ok(keys):return sum(m[key][0]==gt[key][2] for key in keys)
        ms=np.mean(times[k])
        w.writerow([k or "FCN-V2",t,n-t,len(gt)-t,t/n,t/len(gt),2*t/(n+len(gt)),err.mean(),np.percentile(err,95),ok(m),ok(m)/t,ok(m)/len(gt),len(clean),ok(clean),len(common),ok(common),np.mean([m[key][1] for key in common]),ms,np.percentile(times[k],95),1000/ms])
