from pathlib import Path
import subprocess,json
def meta(path):
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,duration,nb_frames','-of','json',str(path)]))['streams'][0]
d=Path('results')
paths=sorted(Path('..').glob('*/*/*/*.mp4'))
out=[]
for i,p in enumerate(paths,1):
 files=list(d.glob(f'{i:02}_*.mp4'))
 if not files:continue
 f=files[0];a=meta(p);b=meta(f)
 diff=abs(float(a['duration'])-float(b['duration']))
 if diff>.15 or (b['width'],b['height'],b['codec_name'])!=(1280,720,'h264'):print('CHECK',f,diff)
 out.append((f.name,str(p),b['duration'],b['nb_frames']))
print(len(out),sum(float(t[2]) for t in out),sum(int(t[3]) for t in out))
if len(out)==38:
 import csv
 with open(d/'index.csv','w',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['识别视频','原视频（相对dual文件夹）','时长（秒）','帧数']);w.writerows(out)
