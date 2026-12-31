from temporal21 import Temporal
from video_data import *
import video_metrics as vm
import csv
out=root/'v32'
names=[k+'_'+d for d in ['cpu','cuda'] for k in ['v21','v3b','v31','v32','adj']]
def read(k,i):
    if k=='ref':return baseline(k,i)
    with (out/'live'/k/f'{i}.jsonl').open() as f:
        return [(ms,[r[:3] for r in items]) for ms,items in map(json.loads,f)]
baseline=vm.read
if __name__=='__main__':
    result={}
    for i,p in videos.items():
        if not (out/f'speed_{i}.csv').exists():continue
        result[i]=None
    vm.read=read
    vm.names=names
    for i in result:result[i]=vm.evaluate(i,videos[i])
    with (out/('summary.csv' if len(result)==8 else 'partial.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        with (vm.folder/'summary.csv').open() as src:
            header=next(csv.reader(src))
        w.writerow(header)
        for k in names:
            def save(i,s):
                r=vm.row(k,i,s)
                w.writerow(r)
            for i,r in result.items():save(i,r[k])
            first=next(iter(result.values()))[k]
            s={key:sum([r[k][key] for r in result.values()],[] if isinstance(v,list) else 0) for key,v in first.items()}
            save('all',s)
            if 4 in result and 7 in result:
                far={key:result[4][k][key]+result[7][k][key] for key in first}
                save('5m',far)
    print('videos',len(result))
