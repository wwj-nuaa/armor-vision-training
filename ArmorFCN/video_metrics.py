from video_data import *
import csv
names=['original_cpu','ort_cpu','original_cuda','ort_cuda']
folder=root/'video_results'
def read(name,i):
    with (folder/name/f'{i}.jsonl').open() as f:
        return [json.loads(l) for l in f]
def boxes(items):
    return [(c,np.array(q),d) for c,q,d in items]
def bounds(q):
    return (*q.min(0),*q.max(0))
def iou(a,b):
    x,y,r,s=a
    u,v,m,n=b
    area=max(0,min(r,m)-max(x,u))*max(0,min(s,n)-max(y,v))
    return area/max(1,(r-x)*(s-y)+(m-u)*(n-v)-area)
def match(a,b,t):
    aa=[bounds(q) for _,q,_ in a]
    bb=[bounds(q) for _,q,_ in b]
    pairs=sorted(((iou(l,r),j,k) for j,l in enumerate(aa) for k,r in enumerate(bb) if a[j][0]==b[k][0]),reverse=True)
    taken=set()
    out={}
    for s,j,k in pairs:
        if s<t:break
        if j not in out and k not in taken:
            out[j]=k
            taken.add(k)
    return out

def evaluate(i,p):
    refs=read('ref',i)
    data={k:read(k,i) for k in names}
    assert all(len(x)==len(refs) for x in data.values())
    stats={k:dict(ms=[],ref=0,pred=0,tp=0,right=0,flips=[],jitter=[],common_flips=[],common_jitter=[],common_right=[],empty=0,no_output=0,no_correct_id=0) for k in names}
    prev=[]
    history={}
    for j,(_,items) in enumerate(refs):
        ref=boxes(items)
        if i==4: # fixed red tape on the stack, not a plate
            ref=[r for r in ref if np.linalg.norm(r[1].mean(0)-[2565,498])>50]
        links=match(ref,prev,.3)
        hist={}
        for k in names:
            t,items=data[k][j]
            det=boxes(items)
            m=match(ref,det,.5)
            s=stats[k]
            s['ms'].append(t)
            s['no_output']+=int(not det)
            s['no_correct_id']+=int(not any(c==int('蓝' in str(p)) and d==int(p.parent.name[0]) for c,q,d in det))
            s['ref']+=len(ref)
            s['pred']+=len(det)
            s['tp']+=len(m)
            s['empty']+=int(not ref)
            for l,r in m.items():
                c,q,d=det[r]
                good=d==int(p.parent.name[0])
                s['right']+=int(good)
                old=history.get(links.get(l),{}).get(k)
                flip=jit=None
                if old:
                    flip=int(old[1]!=d)
                    s['flips'].append(flip)
                    if old[2] is not None:
                        jit=np.linalg.norm(old[0]-(q+old[2])*.5,axis=1).mean()
                        s['jitter'].append(jit)
                hist.setdefault(l,{})[k]=(q,d,old[0] if old else None,flip,jit,good)
        for h in hist.values():
            if len(h)<len(names):continue
            for pos,label in [(3,'common_flips'),(4,'common_jitter'),(5,'common_right')]:
                if all(v[pos] is not None for v in h.values()):
                    for k in names:stats[k][label].append(h[k][pos])
        prev,history=ref,hist
    return stats

def row(k,i,s):
    avg=lambda x:float(np.mean(x)) if len(x) else None
    return [k,i,len(s['ms']),s['ref'],s['pred'],s['tp'],s['empty'],1-s['tp']/max(1,s['pred']),1-s['tp']/max(1,s['ref']),s['right']/max(1,s['tp']),avg(s['flips']),avg(s['jitter']),len(s['common_right']),avg(s['common_right']),len(s['common_flips']),avg(s['common_flips']),len(s['common_jitter']),avg(s['common_jitter']),np.percentile(s['common_jitter'],95) if s['common_jitter'] else None,avg(s['ms']),1000/avg(s['ms']),np.percentile(s['ms'],95),s['no_output'],s['no_correct_id']]
if __name__=='__main__':
    result={}
    for i,p in videos.items():
        if all((folder/k/f'{i}.jsonl').exists() for k in names+['ref']):
            result[i]=evaluate(i,p)
    assert result
    with open(folder/('summary.csv' if len(result)==8 else 'partial.csv'),'w',newline='') as f:
        w=csv.writer(f)
        w.writerow('model video frames reference predictions matched empty_ref_frames unmatched_pred_rate miss_rate digit_accuracy flip_rate jitter_px common_targets common_accuracy common_pairs common_flip_rate common_triples common_jitter_px common_jitter_p95_px run_ms run_fps run_p95_ms no_output_frames no_correct_color_digit_frames'.split())
        for k in names:
            for i,r in result.items():w.writerow(row(k,i,r[k]))
            first=next(iter(result.values()))[k]
            s={key:sum([r[k][key] for r in result.values()],[] if isinstance(v,list) else 0) for key,v in first.items()}
            line=row(k,'all',s)
            w.writerow(line)
            print([round(x,5) if isinstance(x,float) else x for x in line])
