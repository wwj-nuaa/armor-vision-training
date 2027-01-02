"""Build and test the Fast10 CPU refresh from the verified platform release."""
import json, os, platform, subprocess, sys, tempfile, zipfile
from pathlib import Path
from build import PLATFORM, WIN, BASE, fetch, digest
from verify import cases, inspect_json, cv2

src = Path(__file__).resolve().parent / 'fast10'
out = Path('dist')
out.mkdir(exist_ok=True)
name = f'Fast10-{PLATFORM}.zip'
lock = src.parents[1] / 'reports/platforms/SHA256SUMS.txt'
hashes = {n:h for h,n in map(str.split, lock.read_text().splitlines())}
base = fetch('platforms-v1',name,hashes[name],Path('downloads'))
pkg = out / name
with zipfile.ZipFile(base) as old, zipfile.ZipFile(pkg,'w',zipfile.ZIP_DEFLATED) as z:
    for f in old.namelist():
        if f != 'p95/cpu.py':
            data = old.read(f)
            if f == 'README.md':
                data += (src/'README.md').read_bytes()
            z.writestr(f,data)
    z.writestr('p95/cpu.py',"""def Model(name):
    if name.startswith('Dual'):
        from idle.last import Dual
        return Dual(name)
    from idle.nextcpu import Next
    return Next(name)
""")
    z.writestr('idle/__init__.py','')
    for f in ['nextcpu.py','last.py']:
        z.write(src/f,'idle/'+f)
    for n in ['dual','norm']:
        f = n+'.dll' if WIN else 'lib'+n+'.so'
        z.write(Path('native')/f,'idle/'+f)
video = Path(sys.argv[1]).resolve()
cap = cv2.VideoCapture(str(video))
frames = int(cap.get(7))
cap.release()
assert frames > 0
report = dict(os=platform.platform(), python=platform.python_version(), file=name,
              sha256=digest(pkg), frames=frames, tests=[])
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(pkg) as z:
        assert z.testzip() is None
        z.extractall(tmp)
    for i,args in enumerate(cases('Fast10')):
        output = Path(tmp)/f'{i}.jsonl'
        subprocess.run([sys.executable,'run_model.py',str(video),str(output),*args],
                       cwd=tmp,check=True,timeout=180)
        hits,boxes = inspect_json(output,frames)
        print(args,hits,boxes,flush=True)
        report['tests'].append(dict(args=args,hits=hits,boxes=boxes))
assert len(report['tests']) == 18
(out/(PLATFORM+'.json')).write_bytes(json.dumps(report,indent=2).encode())
