"""Unzip each candidate in isolation, run its documented CLI and validate every frame."""
from pathlib import Path
import argparse, json, os, platform, subprocess, sys, tempfile, zipfile
from build import digest, PLATFORM, sources
import cv2


def cases(name):
    if name=='Fast10':
        for model in 'Lite S Dual1 Dual2 Dual3 V2ORT V21 V3B V31 V32'.split():
            yield ['--model',model]
            if model not in ['Lite','S']:
                yield ['--model',model,'--p95']
    elif name in ('Lite120','K10-Lite','K10-OpenVINO'):
        for mode in {'Lite120':['hybrid','int8','fp32'],'K10-Lite':['fast','edge','pure'],
                     'K10-OpenVINO':['compact','split']}[name]:
            yield ['--mode',mode]
    else:
        yield []


def inspect_json(path,frames):
    rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    assert len(rows)==frames,(len(rows),frames)
    hits=0
    total=0
    for i,row in enumerate(rows):
        assert row['frame']==i
        json.dumps(row,allow_nan=False)
        targets=next(row[k] for k in ('results','detections','targets') if k in row)
        assert isinstance(targets,list)
        for d in targets:
            if isinstance(d,list):
                assert len(d)>=3 and d[0] in [0,1]
                assert (len(d)==12 and d[9] in (1,3,4,7)) or (len(d[1])==4 and d[2] in (1,3,4,7))
            else:
                assert any(k in d for k in ('box','bbox_xyxy','corners')),d
                if 'digit' in d and d['digit'] is not None:
                    assert str(d['digit']) in ('1','3','4','7'),d
        hits+=bool(targets)
        total+=len(targets)
    assert total>0,'No detections'
    return hits,total


def check(folder,video,output,quick=False):
    cap=cv2.VideoCapture(str(video))
    frames=int(cap.get(7))
    cap.release()
    assert frames>0
    packages=sorted(folder.glob('*-'+PLATFORM+'.zip'))
    assert len(packages)==22,len(packages)
    output.mkdir(parents=True,exist_ok=True)
    summary=dict(platform=PLATFORM,os=platform.platform(),python=platform.python_version(),
                 frames=frames,video_sha256=digest(video),packages={})
    failed=[]
    for pkg in packages:
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with zipfile.ZipFile(pkg) as z:
                assert z.testzip() is None
                z.extractall(root)
            name=(root/'model.txt').read_text()
            results=[]
            summary['packages'][name]=dict(file=pkg.name,sha256=digest(pkg),tests=results)
            for k,extra in enumerate(cases(name)):
                if quick and k:
                    break
                path=root/('output'+str(k)+'.jsonl')
                env=dict(os.environ,YOLO_CONFIG_DIR=str(root/'settings'),PYTHONUTF8='1',
                         OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
                case={'args':' '.join(extra) or 'default'}
                results.append(case)
                try:
                    proc=subprocess.run([sys.executable,'run_model.py',str(video),str(path),*extra],
                                        cwd=root,capture_output=True,env=env,timeout=180)
                    if proc.returncode:
                        print((proc.stdout+proc.stderr).decode(errors='replace')[-1600:],flush=True)
                        raise ValueError('exit '+str(proc.returncode))
                    hits,boxes=inspect_json(path,frames)
                    case.update(status='pass',hits=hits,boxes=boxes)
                except Exception as exc:
                    case.update(status='fail',error=str(exc)[:300])
                    failed.append((name,extra))
                print(name,case,flush=True)
        (output/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if failed:
        raise SystemExit(str(failed))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('packages',type=Path)
    p.add_argument('video',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--quick',action='store_true')
    args=p.parse_args()
    check(args.packages,args.video.resolve(),args.output,args.quick)
