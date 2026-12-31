from video_metrics import *
from collections import Counter
for i in videos:
 if (folder/'ref'/f'{i}.jsonl').exists():
    data=read('ref',i)
    pts=np.array([np.mean(q,axis=0) for _,det in data for _,q,_ in det])
    print(i,len(data),len(pts),Counter(map(tuple,np.round(pts/40).astype(int).tolist())).most_common(6))
