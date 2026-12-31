from trial import *
cv2.setNumThreads(2)
cap=cv2.VideoCapture(str(videos[14]),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
assert cap.set(cv2.CAP_PROP_POS_FRAMES,2088)
assert int(cap.get(cv2.CAP_PROP_POS_FRAMES))==2088
frames=[]
for _ in range(72):
    ok,x=cap.read();assert ok
    frames.append(simulate(x[680:2060,300:3540]))
cap.release()
conf=json.loads((d/'config.json').read_text())
with open('replay.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['version','n','mean','p95','p99','max','response99','late','hz','cpu'])
    for k in ['Tune32','Tune8','FP32','INT8','Hybrid']:
        m=Model(*conf[k])
        for a in frames[:10]:m.run(a)
        m.reset()
        ts,_,cpu,elapsed=paced(m,frames*20,False)
        t=ts[:,-2];r=ts[:,-1]
        np.savetxt(k+'_replay.csv',ts,delimiter=',',header='prep,det,decode,warp,cls,temporal,total,service,response',comments='')
        line=[k,len(t),t.mean(),*np.percentile(t,[95,99]),t.max(),np.percentile(r,99),sum(r>1000/120),len(t)/elapsed,cpu*100/os.cpu_count()/elapsed]
        print(*line,flush=True);w.writerow(line);f.flush()
        m.close()
