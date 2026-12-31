from evaluate32 import *
def check():
    with (out/'far_frames.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('model video correct frames rate longest_failure'.split())
        for k in names:
            for i in [4,7]:
                p=videos[i]
                data=read(k,i)
                count=bad=longest=0
                for _,rows in data:
                    best=max(rows,key=lambda r:cv2.contourArea(np.float32(r[1])),default=None)
                    if best and best[0]==int('蓝' in str(p)) and best[2]==int(p.parent.name[0]):
                        count+=1
                        bad=0
                    else:bad+=1
                    longest=max(longest,bad)
                w.writerow([k,i,count,len(data),count/len(data),longest])
if __name__=='__main__':check()
