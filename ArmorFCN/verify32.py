import csv,json
from pathlib import Path
from collections import defaultdict
folder=Path('v32')
files=sorted((folder/'live/v32_cuda').glob('*.jsonl'))
assert len(files)==8
for device in ['cpu','cuda']:
    for f in files:
        old=folder/'live'/('v31_'+device)/f.name
        new=folder/'live'/('v32_'+device)/f.name
        with old.open() as a,new.open() as b:
            for i,(s,t) in enumerate(zip(a,b,strict=True)):
                x=json.loads(s)[1]
                y=json.loads(t)[1]
                assert all(l[0]==r[0] and l[1]==r[1] and l[3]==r[3] for l,r in zip(x,y,strict=True))
        print(device,f.name,i+1)
err=defaultdict(set)
for r in csv.DictReader((folder/'blue4_errors.csv').open()):
    err[r['model']].add((r['zero_based_frame'],r['gt_index']))
for device in ['cpu','cuda']:
    a,b=err['v31_'+device],err['v32_'+device]
    print(device,'corrected',len(a-b),'new errors',len(b-a),'overlap',len(a&b))
ids={s:{int(p.stem.split('_')[0]) for p in (Path('../dual/v1/images')/s).glob('*.jpg')} for s in ('train','val','test')}
assert not (ids['train']&ids['test'] or ids['train']&ids['val'] or ids['test']&ids['val'])
for s in ('train','val'):
    mined={int(p.stem.split('_')[1]) for p in folder.glob(s+'_*.npz')}
    assert mined<=ids[s]
    print(s,sorted(mined))
assert ids['test']==set(int(p.stem) for p in files)
print('test',sorted(ids['test']))
