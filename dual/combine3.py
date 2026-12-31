from PIL import Image,ImageDraw,ImageFont
import cv2 as c,numpy as np,subprocess
c.setNumThreads(2)
proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1024','-r','10','-i','-','-c:v','libx264','-threads','6','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','v3/V1_V2_V3.mp4'],stdin=subprocess.PIPE)
for group in [[0,2,5,7],[1,3,4,6]]:
 caps=[c.VideoCapture(d+'/comparison.mp4') for d in ['light','v2','v3']]
 for i in range(240):
  frames=[v.read()[1] for v in caps];assert all(a is not None for a in frames)
  if i%30==0:
   im=Image.new('RGB',(1920,104),'#101b2b');draw=ImageDraw.Draw(im)
   for x,label,color in [(16,'V1   原版','#eebc78'),(656,'V2   光照增强','#72c8ff'),(1296,'V3   颜色校验与时序平滑','#62e9cf')]:
    draw.text((x,4),label,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',30),fill=color)
   title=np.array(im)[:,:,::-1].copy()
   title[48:,:1600]=frames[0][:56]
  out=np.vstack([title]+[np.hstack([c.resize(a[56+k//2*286:56+(k//2+1)*286,k%2*800:(k%2+1)*800],(640,230),interpolation=c.INTER_AREA) for a in frames]) for k in group])
  out[104:,639:641]=140;out[104:,1279:1281]=140;proc.stdin.write(out.tobytes())
  if i%30==15 and group[0]==0:c.imwrite(f'v3/trio{i//30}.jpg',out)
 for cap in caps:cap.release()
proc.stdin.close();assert proc.wait()==0
