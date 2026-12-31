from sim import *
import csv
now=time.perf_counter
budget=1/120
def paced(m,frames,collect=True):
    times=[];outputs=[]
    cpu=time.process_time();start=now()
    for j,a in enumerate(frames):
        due=start+j*budget
        delta=due-now()
        if delta>0:time.sleep(delta)
        t=now();n=m.run(a);finish=now()
        times.append([*m.ms,(finish-t)*1000,(finish-due)*1000])
        if collect:outputs.append(m.buf[:n].copy())
    wait=start+len(frames)*budget-now()
    if wait>0:time.sleep(wait)
    elapsed=now()-start;used=time.process_time()-cpu
    return np.array(times),outputs,used,elapsed
if __name__=='__main__':
    cv2.setNumThreads(1)
    val=sorted((root.parent/'dual/v1/images/val').glob('*.jpg'))
    assert all(int(p.name[:2]) not in ids for p in val)
    data=[simulate(load(p)) for p in val[::4]]
    frames=[data[i%len(data)] for i in range(180)]
    with open('sweep.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('kind prep det mean p95 p99 late cpu cpu_ms'.split())
        for kind in ['Base','QBoth','QDet','Float']:
            for nt,nd in ([(6,4)] if kind=='Base' else [(6,4),(4,4),(3,4),(2,4),(2,3),(3,3),(2,2),(1,4),(4,6)]):
                m=Model(kind,nt,nd)
                for a in data:m.run(a)
                ts,_,cpu,wall=paced(m,frames,False);m.close()
                t=ts[:,-2]
                r=[kind,nt,nd,t.mean(),*np.percentile(t,[95,99]),np.mean(ts[:,-1]>1000/120),cpu/wall/os.cpu_count()*100,cpu*1000/len(t)]
                print(*r,flush=True);w.writerow(r);f.flush()
