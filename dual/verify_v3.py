from pathlib import Path
import subprocess,csv,json,hashlib,concurrent.futures
dest=Path('results_V3_smooth')
def info(p):
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=duration,nb_frames,width,height,codec_name','-of','json',str(p)]))['streams'][0]
def check(pair):
 i,p=pair
 f,=dest.glob(f'{i:02}_V3_*.mp4')
 a,b=info(p),info(f)
 diff=abs(float(a['duration'])-float(b['duration']))
 assert diff<.02 and (b['width'],b['height'],b['codec_name'])==(1280,720,'h264')
 subprocess.run(['ffmpeg','-v','error','-xerror','-threads','3','-i',str(f),'-f','null','-'],check=True)
 return [i,f.name,str(p),float(b['duration']),int(b['nb_frames']),diff]
paths=sorted(Path('..').glob('*/*/*/*.mp4'))
assert len(paths)==38
with concurrent.futures.ThreadPoolExecutor(3) as pool:rows=list(pool.map(check,enumerate(paths,1)))
with open(dest/'index.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['序号','V3 视频','原片（相对 dual）','时长（秒）','帧数','时长差（秒）']);w.writerows(rows)
print(len(rows),sum(r[3] for r in rows),sum(r[4] for r in rows),max(r[5] for r in rows))
old=list(csv.DictReader(open('v1_before_v3_export.csv',encoding='utf-8-sig')))
for r in old:
 with open(r['Path'],'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest().upper()==r['Hash']
print('V1 verified',len(old))
