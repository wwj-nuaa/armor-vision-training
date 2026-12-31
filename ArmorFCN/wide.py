from video_data import *
# Display eight evenly spaced frames per video, with just the vehicle band at half scale.
for i,p in videos.items():
    if i not in [12,14]:continue
    v=cv2.VideoCapture(str(p))
    records=[]
    shots=[]
    for j in np.linspace(.0625,.9375,8):
        index=int(j*v.get(7))
        v.set(1,index)
        ok,raw=v.read()
        assert ok
        a=raw[680:2060,300:3540]
        b=int('蓝' in str(p))
        z=cv2.subtract(a[:,:,0 if b else 2],a[:,:,2 if b else 0])
        yy,xx=np.where(z>70)
        y0={4:780,7:790,12:630,14:605,20:500,22:600,31:825,35:880}[i]
        keep=(abs(yy-y0)<180)&(xx>300)&(xx<2860)
        x=int(np.median(xx[keep])) if keep.any() else 1620
        x=max(800,min(2440,x))
        y=y0-240
        records.append([index,x-800,y])
        shots.append(cv2.resize(a[y:y+320+160,x-800:x+800],(500,150),interpolation=cv2.INTER_AREA))
    v.release()
    np.savetxt(f'audit/w{i}.txt',records,fmt='%d')
    cv2.imwrite(f'audit/w{i}.jpg',np.vstack([np.hstack(shots[j:j+2]) for j in range(0,8,2)]))

