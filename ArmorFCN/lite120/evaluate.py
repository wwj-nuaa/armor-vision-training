from sim import *
import csv
sys.path.insert(0,str(root))
import video_metrics as vm
out=d
names=list(json.loads((d/'config.json').read_text()))
def report():
    read0=vm.read
    def read(k,i):
        if k=='ref':return read0(k,i)
        with (out/f'{k}_{i}.jsonl').open() as f:return list(map(json.loads,f))
    vm.names=names;vm.read=read
    stats={i:vm.evaluate(i,p) for i,p in videos.items()}
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        with (vm.folder/'summary.csv').open() as src:w.writerow(next(csv.reader(src))+['joint_rate','p99_ms'])
        for k in names:
            def save(i,s):
                w.writerow(vm.row(k,i,s)+[s['right']/max(1,s['ref']),np.percentile(s['ms'],99)])
            for i,r in stats.items():save(i,r[k])
            first=next(iter(stats.values()))[k]
            s={key:sum([r[k][key] for r in stats.values()],[] if isinstance(v,list) else 0) for key,v in first.items()}
            assert len(s['ms'])==18664
            save('all',s)

if __name__=='__main__':
    report()
