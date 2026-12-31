"""Run V2.2-Lite or S on one video, following compare22.py preprocessing."""
import argparse
from types import SimpleNamespace
from bench import cv2, ort, Temporal, run, out, json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('video')
    p.add_argument('output')
    p.add_argument('--model', choices=['Lite','S'],default='Lite')
    args=p.parse_args()
    cap=cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise OSError(args.video)
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=6
    cv2.setNumThreads(6)
    def load(name):
        return ort.InferenceSession(str(out/(name+'.onnx')),cfg,providers=['CPUExecutionProvider'])
    model=SimpleNamespace(det=load(args.model),cls=load('tiny'),tracker=Temporal(cap.get(5) or 60))
    size={'Lite':(576,432),'S':(640,480)}[args.model]
    n=0
    try:
        with open(args.output,'x',encoding='utf-8') as f:
            while True:
                ok,frame=cap.read()
                if not ok:
                    break
                h,w=frame.shape[:2]
                x,y=round(w*300/3840),round(h*680/2160)
                roi=frame[y:round(h*2060/2160),x:round(w*3540/3840)]
                rows,t=run(model,roi,size,True)
                det=[dict(color=['red','blue'][c],corners=[[a+x,b+y] for a,b in q],
                          digit=d,track_id=i,digit_score=s) for c,q,d,i,s in rows]
                print(json.dumps(dict(frame=n,inference_ms=t[-1],detections=det)),file=f)
                n+=1
            if not n or (cap.get(7)>0 and n!=int(cap.get(7))):
                raise RuntimeError(f'Unexpected frame count: {n}')
    finally:
        cap.release()

if __name__=='__main__':
    main()
