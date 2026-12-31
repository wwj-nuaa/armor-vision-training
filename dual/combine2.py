from PIL import Image,ImageDraw,ImageFont
import cv2 as c,numpy as np,subprocess
from pathlib import Path
c.setNumThreads(2)
proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1600x1232','-r','10','-i','-','-c:v','libx264','-threads','6','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','v2/V1_vs_V2.mp4'],stdin=subprocess.PIPE)
for group in [[0,2,5,7],[1,3,4,6]]:
 caps=[c.VideoCapture(d+'/comparison.mp4') for d in ['light','v2']]
 for i in range(240):
  frames=[v.read()[1] for v in caps];assert all(a is not None for a in frames)
  if i%30==0:
   im=Image.new('RGB',(1600,88),'#101b2b');draw=ImageDraw.Draw(im)
   for x,label,color in [(16,'V1   原版','#eebc78'),(816,'V2   光照增强版','#62e9cf')]:
    draw.text((x,2),label,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',26),fill=color)
   title=np.array(im)[:,:,::-1].copy()
   title[34:]=frames[0][1:55]
  out=np.vstack([title]+[np.hstack([a[56+k//2*286:56+(k//2+1)*286,k%2*800:(k%2+1)*800] for a in frames]) for k in group])
  out[88:,799:801]=140;proc.stdin.write(out.tobytes())
  if i%30==15 and group[0]==0:c.imwrite(f'v2/pair{i//30}.jpg',out)
 for cap in caps:cap.release()
proc.stdin.close();assert proc.wait()==0
