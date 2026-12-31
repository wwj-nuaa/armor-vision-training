from ort3b import V3B
from video_data import *
from collections import Counter
from texture32 import plane
out=root/'v32'
axis=np.linspace(0,1,40,dtype=np.float32)
u,v=np.meshgrid(axis,axis)
weights=np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],-1)
def texture(a,q):
    return cv2.remap(plane(a),weights@np.float32(q),None,cv2.INTER_LINEAR)
if __name__=='__main__':
    cv2.setNumThreads(5)
    detector=V3B('cpu',threads=6)
    paths=sorted(root.parent.glob('*/*/*/*.mp4'))
    train_ids={int(p.stem.split('_')[0]) for p in (base/'v1/images/train').glob('*.jpg')}
    assert not train_ids.intersection(videos)
    for i in [1,2,3,5,8,9,0,6]:
        split='train' if i in train_ids else 'val'
        p=paths[i]
        assert '5m' in str(p) and i not in videos
        dest=out/f'{split}_{i}.npz'
        if dest.exists():continue
        cap=cv2.VideoCapture(str(p))
        frames=set(np.linspace(0,int(cap.get(7))-1,245 if split=='train' else 80).astype(int))
        angles=[];items=[];hard=[];teacher=[];idx=[]
        for j in range(max(frames)+1):
            assert cap.grab()
            if j not in frames:continue
            ok,a=cap.retrieve()
            assert ok
            a=a[680:2060,300:3540]
            det,logits=detector.raw(a)
            d='1347'.index(p.parent.name[0])
            for (c,q,digit),z in zip(det,logits):
                q=np.float32(q)
                if c!=int('蓝' in str(p)) or not 35<np.ptp(q[:,1])<165:continue
                if np.linalg.norm(q.mean(0)-[2565,498])<50:continue
                crop=warp(a,q)
                diff=cv2.subtract(crop[:,:,0 if c else 2],crop[:,:,2 if c else 0])
                if (diff>40).mean()<.06:continue
                items.append(texture(a,q))
                angles.append(np.linalg.norm(q[1]-q[0])/max(1,np.linalg.norm(q[3]-q[0])))
                hard.append(1-float(np.exp(z-z.max())[d]/np.exp(z-z.max()).sum()))
                teacher.append(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY))
                idx.append(j)
        cap.release()
        assert items
        np.savez(dest,x=items,teacher=teacher,digit=d,hard=hard,frames=idx,aspect=angles)
        print(split,i,p,len(items),np.mean(hard),flush=True)
