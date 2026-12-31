from evaluate32 import *
from collections import Counter
with (out/'blue4_errors.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model','zero_based_frame','gt_index','gt_digit','digit','aspect','center_x_roi','center_y_roi'])
    refs=read('ref',7)
    outputs={k:read(k,7) for k in names}
    counts=Counter()
    for j,(_,reference) in enumerate(refs):
        ref=vm.boxes(reference)
        det={k:vm.boxes(a[j][1]) for k,a in outputs.items()}
        match={k:vm.match(ref,v,.5) for k,v in det.items()}
        for l in set.intersection(*(set(v) for v in match.values())):
            for k in names:
                c,q,d=det[k][match[k][l]]
                counts[k]+=1
                r=ref[l][1]
                ratio=(np.linalg.norm(r[1]-r[0])+np.linalg.norm(r[2]-r[3]))/(np.linalg.norm(r[3]-r[0])+np.linalg.norm(r[2]-r[1]))
                if d!=4:writer.writerow([k,j,l,4,d,ratio,*r.mean(0)])
    print(counts)
with (out/'blue4_all_outputs.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model','predictions','digit_4','rate','frames_without_correct_id'])
    for k,seq in outputs.items():
        n=sum(len(a) for _,a in seq)
        right=sum(r[2]==4 for _,a in seq for r in a)
        writer.writerow([k,n,right,right/n,sum(not any(r[2]==4 and r[0]==1 for r in a) for _,a in seq)])
