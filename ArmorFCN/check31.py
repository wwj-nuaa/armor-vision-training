from speed31 import *
def check():
    models={k:{'v31':V31,'v21':V21,'v3b':V3B}[k.split('_')[0]](k.split('_')[1]) for k in keys}
    cv2.setNumThreads(6)
    rows={k:[] for k in keys}
    for i in (4,7):
        cap=cv2.VideoCapture(str(videos[i]))
        for j in range(112):
            ok,a=cap.read()
            assert ok
            a=a[680:2060,300:3540]
            for k in keys[j%6:]+keys[:j%6]:
                fn=models[k]
                if not j:fn.reset(cap.get(5))
                t=time.perf_counter()
                fn(a)
                if j>=16:rows[k].append((time.perf_counter()-t)*1000)
        cap.release()
    with (out/'far_speed_check.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['name','samples','mean_ms','p95_ms','fps'])
        for k,x in rows.items():
            row=[k,len(x),np.mean(x),np.percentile(x,95),1000/np.mean(x)]
            w.writerow(row)
            print(row,flush=True)
if __name__=='__main__':check()
