import numpy as np,csv,json
from pathlib import Path
for path in sorted(Path('.').glob('frames*.csv')):
    i=path.stem[6:]
    rows=list(csv.DictReader(path.open()))
    def results(k):return [json.loads(s)[1] for s in open(f'{k}_{i}.jsonl')]
    ref=results('Lite')
    for k in ['Prep','OV']:
        alt=results(k)
        t=np.array([float(r['total']) for r in rows if r['model']==k])
        print(i,k,len(t),round(t.mean(),3),round(np.percentile(t,95),3),sum(a!=b for a,b in zip(ref,alt)),sum([[(p[0],p[2]) for p in a]!=[(p[0],p[2]) for p in b] for a,b in zip(ref,alt)]))
