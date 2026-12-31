"""Run optimized FCN-V2 on a raw 3840x2160 source. Coordinates are full-frame pixels."""
import argparse
from ort_video import V2ORT,cv2,time,json,Path
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('video',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--cv-threads',type=int,default=6)
    args=parser.parse_args()
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened(): raise OSError(args.video)
    model=V2ORT(args.device,args.threads)
    cv2.setNumThreads(args.cv_threads)
    n=0
    try:
        with args.output.open('x',encoding='utf8') as f:
            while True:
                ok,a=cap.read()
                if not ok:break
                h,w=a.shape[:2]
                left,top=round(w*300/3840),round(h*680/2160)
                roi=a[top:round(h*2060/2160),left:round(w*3540/3840)]
                t=time.perf_counter()
                det=model(roi)
                ms=(time.perf_counter()-t)*1000
                rows=[dict(color=['red','blue'][c],corners=[[x+left,y+top] for x,y in q],digit=d) for c,q,d in det]
                print(json.dumps(dict(frame=n,inference_ms=ms,detections=rows)),file=f)
                n+=1
            if n!=int(cap.get(7)):raise RuntimeError(f'Expected {cap.get(7)} frames, got {n}')
    finally:cap.release()
if __name__=='__main__':main()

