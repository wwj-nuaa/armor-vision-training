from evaluate32 import *
import video_metrics as vm
from collections import defaultdict
def quality():
    result=defaultdict(list)
    confusion=defaultdict(int)
    angles=defaultdict(list)
    for i,p in videos.items():
        if not (out/f'speed_{i}.csv').exists():continue
        refs=read('ref',i)
        data={k:read(k,i) for k in names}
        for j,(_,items) in enumerate(refs):
            ref=vm.boxes(items)
            if i==4:ref=[r for r in ref if np.linalg.norm(r[1].mean(0)-[2565,498])>50]
            dets={k:vm.boxes(data[k][j][1]) for k in names}
            matches={k:vm.match(ref,v,.5) for k,v in dets.items()}
            common=set.intersection(*(set(v) for v in matches.values()))
            for l in common:
                r=ref[l][1]
                width=np.linalg.norm(r[1]-r[0])+np.linalg.norm(r[2]-r[3])
                height=np.linalg.norm(r[3]-r[0])+np.linalg.norm(r[2]-r[1])
                band='narrow' if width<.65*height else 'wide'
                for k in names:
                    _,q,d=dets[k][matches[k][l]]
                    angles[k,i,band].append(int(d==int(p.parent.name[0])))
                    confusion[k,i,int(p.parent.name[0]),d]+=1
                    result[k,i].append(np.linalg.norm(q-ref[l][1],axis=1).mean())
    with (out/'aspect.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','video','band','targets','correct','accuracy'])
        for key,values in sorted(angles.items()):w.writerow([*key,len(values),sum(values),np.mean(values)])
    with (out/'confusion.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','video','truth','prediction','count'])
        for key,count in sorted(confusion.items()):w.writerow([*key,count])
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
