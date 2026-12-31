from trial import *
from multiprocessing import get_context,shared_memory
import traceback
B=72
def worker(pipe,key,conf,shmname):
    try:
        shm=shared_memory.SharedMemory(name=shmname)
        buf=np.ndarray((B,1080,1440,3),np.uint8,buffer=shm.buf)
        m=Model(*conf)
        pipe.send('ready')
        while True:
            job=pipe.recv()
            if job is None:break
            start,n=job
            if start==0:
                for a in buf[:10]:m.run(a)
                m.reset()
            ts,raw,cpu,wall=paced(m,buf[:n])
            output=[]
            for preds in raw:
                batch=[]
                for x in preds:
                    q=x[1:9].reshape(4,2).copy()
                    q[:,0]*=3240/1440
                    q[:,1]=(q[:,1]-233)*(1380/613)
                    batch.append([int(x[0]),q.tolist(),int(x[9])])
                output.append(batch)
            pipe.send((ts,output,cpu,wall))
        m.close();shm.close()
    except Exception:
        pipe.send(traceback.format_exc())
        raise
def test():
    from contextlib import ExitStack
    configs=json.loads((d/'config.json').read_text())
    ctx=get_context('spawn');workers={};shm=shared_memory.SharedMemory(create=True,size=B*1080*1440*3)
    buf=np.ndarray((B,1080,1440,3),np.uint8,buffer=shm.buf)
    cv2.setNumThreads(4)
    try:
        for k,conf in configs.items():
            conn,child=ctx.Pipe()
            p=ctx.Process(target=worker,args=(child,k,conf,shm.name))
            p.start();child.close()
            workers[k]=(p,conn)
            status=conn.recv();assert status=='ready',status
        for i,path in videos.items():
            final=d/f'frames{i}.csv'
            if final.exists():continue
            cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,4])
            assert cap.isOpened()
            n=int(cap.get(7))
            with ExitStack() as stack:
                def wr(name):return stack.enter_context((d/name).open('w',newline=''))
                logs={k:wr(f'{k}_{i}.jsonl') for k in workers}
                rows=csv.writer(wr(f'frames{i}.tmp'))
                rows.writerow('frame model prep det decode warp cls temporal total service response'.split())
                blocks=csv.writer(wr(f'cpu{i}.csv'));blocks.writerow('start count model cpu_seconds wall_seconds'.split())
                for start in range(0,n,B):
                    count=min(B,n-start)
                    for j in range(count):
                        ok,src=cap.read();assert ok
                        buf[j]=simulate(src[680:2060,300:3540])
                    keys=list(workers);shift=(start//B+i)%len(keys)
                    for k in keys[shift:]+keys[:shift]:
                        p,pipe=workers[k]
                        pipe.send((start,count))
                        ret=pipe.recv()
                        if isinstance(ret,str):raise RuntimeError(ret)
                        ts,res,cpu,wall=ret
                        blocks.writerow([start,count,k,cpu,wall])
                        for j,(t,r) in enumerate(zip(ts,res)):
                            rows.writerow([start+j,k,*t])
                            print(json.dumps([t[-2],r]),file=logs[k])
                    if start%(B*5)==0:print(i,start+count,n,time.ctime(),flush=True)
                assert not cap.read()[0]
            cap.release();final.with_suffix('.tmp').replace(final)
            print('complete',i,time.ctime(),flush=True)
    finally:
        for p,pipe in workers.values():
            if p.is_alive():pipe.send(None)
        for p,pipe in workers.values():p.join();print('worker exit',p.exitcode)
        shm.close();shm.unlink()
if __name__=='__main__':test()
