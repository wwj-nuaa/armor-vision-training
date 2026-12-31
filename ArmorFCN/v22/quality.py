from compare22 import *
from audit_labels import centers,ignore
from video_metrics import boxes
def read(k,i):
    if k=='ref':return vm.read(k,i)
    with (out/f'{k}_{i}.jsonl').open() as f:return list(map(json.loads,f))
def points(coords,j,h,scale,left,top):
    return [np.array([left+scale*(x%500),top+scale*(y%h)]) for x,y in coords if y//h*2+x//500==j]
with open(out/'audit.csv','w',newline='') as file:
    w=csv.writer(file)
    w.writerow('model video frame targets matched false missed ignored digit_correct'.split())
    for k in names+['ref']:
        total=np.zeros(6,int)
        for i,p in videos.items():
            if not (out/f'frames{i}.csv').exists():continue
            wide=i in [12,14]
            prefix='w' if wide else ''
            h,scale=(150,3.2) if wide else (180,2)
            data=read(k,i)
            for j,(idx,left,top) in enumerate(np.loadtxt(root/f'audit/{prefix}{i}.txt',dtype=int)):
                args=(j,h,scale,left,top)
                truth=points(centers[i],*args)
                excl=points(ignore[i],*args)
                matched=set()
                fp=ig=correct=0
                radius={4:32,7:32,12:72,14:72}.get(i,56)
                for c,q,d in boxes(data[idx][1]):
                    a=q.mean(0)
                    if k=='ref' and i==4 and np.linalg.norm(a-[2565,498])<50:continue
                    dist,l=min([(np.linalg.norm(a-b),l) for l,b in enumerate(truth) if l not in matched],default=(1e6,-1))
                    if dist<=radius and c==int('蓝' in str(p)):
                        matched.add(l)
                        correct+=int(d==int(p.parent.name[0]))
                    elif any(np.linalg.norm(a-b)<=radius for b in excl):ig+=1
                    else:fp+=1
                counts=[len(truth),len(matched),fp,len(truth)-len(matched),ig,correct]
                w.writerow([k,i,idx,*counts])
                total+=counts
        print(k,total)

from collections import defaultdict
def quality():
    result=defaultdict(list)
    for i,p in videos.items():
        if not (out/f'frames{i}.csv').exists():continue
        refs=read('ref',i)
        data={k:read(k,i) for k in names}
        for j,(_,items) in enumerate(refs):
            ref=vm.boxes(items)
            if i==4:ref=[r for r in ref if np.linalg.norm(r[1].mean(0)-[2565,498])>50]
            dets={k:vm.boxes(data[k][j][1]) for k in names}
            matches={k:vm.match(ref,v,.5) for k,v in dets.items()}
            common=set.intersection(*(set(v) for v in matches.values()))
            for l in common:
                for k in names:
                    q=dets[k][matches[k][l]][1]
                    result[k,i].append(np.linalg.norm(q-ref[l][1],axis=1).mean())
    with (out/'position.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('model video common_targets mean_px p95_px'.split())
        for k in names:
            total=[]
            for i in videos:
                rows=result[k,i]
                if rows:
                    w.writerow([k,i,len(rows),np.mean(rows),np.percentile(rows,95)])
                    total.extend(rows)
            w.writerow([k,'all',len(total),np.mean(total),np.percentile(total,95)])
if __name__=='__main__':quality()

