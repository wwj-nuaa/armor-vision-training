from sim import *
import subprocess,zipfile
cv2.setNumThreads(2)
frames=[]
for i,p in videos.items():
    cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    for _ in range(2):
        ok,a=cap.read();assert ok
        frames.append(simulate(a[680:2060,300:3540]))
    cap.release()
for mode,kind in [('fp32','Float'),('hybrid','QDet'),('int8','QBoth')]:
    proc=subprocess.run([str(d/'win64/lite_cli.exe'),'1440','1080','120',mode,'4','3'],input=b''.join(a.tobytes() for a in frames),capture_output=True)
    print(mode,proc.returncode,proc.stderr,flush=True)
    assert proc.returncode==0
    data=list(map(json.loads,proc.stdout.splitlines()))
    assert [x['frame'] for x in data]==list(range(len(frames)))
    m=Model(kind,3,4)
    for a,line in zip(frames,data):
        n=m.run(a)
        assert n==len(line['targets'])
        if n:assert np.allclose(m.buf[:n],np.array(line['targets']),rtol=1e-6,atol=.001)
    m.close()
with zipfile.ZipFile('Lite120-win64.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in sorted(Path('win64').rglob('*')):
        if p.is_file():z.write(p)
with zipfile.ZipFile('Lite120-win64.zip') as z:assert z.testzip() is None
