import numpy as np
class Tracker:
 def __init__(self):self.tracks=[]
 def step(self,items):
  # One-to-one association, no boxes are rendered on missed frames.
  result=[];next_tracks=[];used=set()
  for z in sorted(items,key=lambda x:-x[5]):
   center=z[4].mean(0);size=np.ptp(z[4],axis=0)[1]
   options=[(np.linalg.norm(center-t[0])/max(size,t[1]),i) for i,t in enumerate(self.tracks) if i not in used and t[2]==z[1] and .5<size/t[1]<2]
   dist,i=min(options,default=(99,None))
   hist=[]
   if dist<1.55:
    used.add(i);hist=self.tracks[i][3][-3:]
   hist=hist+[z[6]]
   next_tracks.append((center,size,z[1],hist,0))
   if len(hist)==1 and z[5]<.55:continue
   avg=np.average(hist,axis=0,weights=[.58,.72,.88,1][-len(hist):])
   result.append((z[0],z[1],'1347'[int(avg.argmax())],float(avg.max()),z[4]))
  self.tracks=next_tracks+[(*t[:4],1) for i,t in enumerate(self.tracks) if i not in used and t[4]==0]
  return result
