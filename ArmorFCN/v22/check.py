from compare22 import *
m=V21();cv2.setNumThreads(6)
for i,p in videos.items():
    cap=cv2.VideoCapture(str(p));m.reset(cap.get(5));alt=Temporal(cap.get(5))
    for j in range(4):
        ok,a=cap.read();a=a[680:2060,300:3540]
        ref=m(a)
        m.tracker,alt=alt,m.tracker
        r,b=run(m,a)
        m.tracker,alt=alt,m.tracker
        assert ref==r,(i,j)
    cap.release()
    print(i,'verified',flush=True)
