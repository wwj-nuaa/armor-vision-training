from video_data import *
def overview():
    for i,p in videos.items():
        v=cv2.VideoCapture(str(p))
        shots=[]
        for pos in [.15,.55,.85]:
            v.set(1,int(pos*v.get(7)))
            ok,a=v.read()
            assert ok
            a=a[680:2060,300:3540]
            shots.append(cv2.resize(a,(540,230),interpolation=cv2.INTER_AREA))
        cv2.imwrite('scene%d.jpg'%i,np.hstack(shots))
        v.release()
if __name__=='__main__':overview()
