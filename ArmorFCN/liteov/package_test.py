import subprocess,json,numpy as np,cv2,sys,zipfile
from pathlib import Path
base=Path(__file__).resolve().parent
p=sorted(base.parents[1].glob('*/*/*/*.mp4'))[4]
cap=cv2.VideoCapture(str(p));fps=cap.get(5)
frames=[]
for _ in range(16):
    ok,x=cap.read();assert ok
    frames.append(x[680:2060,300:3540].copy())
cap.release()
for w,h in [(3240,1380),(1440,1080)]:
    if w==1440:
        frames=[cv2.copyMakeBorder(cv2.resize(x,(1440,613),interpolation=cv2.INTER_AREA),233,234,0,0,cv2.BORDER_CONSTANT,value=(114,114,114)) for x in frames]
    proc=subprocess.run([str(base/'win64/lite_cli.exe'),str(w),str(h),str(fps if w==3240 else 120),'4'],input=b''.join(a.tobytes() for a in frames),capture_output=True)
    print(w,proc.returncode,proc.stderr)
    assert proc.returncode==0
    data=list(map(json.loads,proc.stdout.splitlines()))
    assert [x['frame'] for x in data]==list(range(16))
    assert all(len(t)==12 and np.isfinite(t).all() for x in data for t in x['targets'])
    if w==3240:
        with open('OV_4.jsonl') as f:
            for x in data:
                gt=json.loads(next(f))[1]
                assert len(gt)==len(x['targets'])
                for (c,q,d),v in zip(gt,x['targets']):
                    assert c==v[0] and d==v[9] and np.allclose(np.ravel(q),v[1:9],atol=.001)
    print('OK',sum(len(x['targets']) for x in data))
with zipfile.ZipFile('V22-Lite-OpenVINO-win64.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for x in sorted(Path('win64').rglob('*')):
        if x.is_file():z.write(x)
with zipfile.ZipFile('V22-Lite-OpenVINO-win64.zip') as z:assert z.testzip() is None
