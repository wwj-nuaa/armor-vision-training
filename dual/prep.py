import cv2 as c,numpy as np
from pathlib import Path
c.setNumThreads(2)
def detect(a,blue):
 b,g,r=c.split(a);x,y=(b,r) if blue else (r,b)
 m=(c.subtract(x,c.max(y,g))>55).astype('uint8')
 for p in c.findContours(c.dilate(m,np.ones((5,5),'uint8')),0,2)[0]:
  x,y,w,h=c.boundingRect(p)
  if not (36<h<330 and .39<w/h<1.55 and x>2 and y>2 and x+w<a.shape[1]-2 and y+h<a.shape[0]-2):continue
  hull=c.convexHull(p)
  if c.contourArea(hull)<.55*w*h or m[y:y+h,x:x+w].mean()>.76:continue
  q=c.approxPolyDP(hull,.045*c.arcLength(hull,True),True)
  if len(q)!=4:q=c.boxPoints(c.minAreaRect(p))
  q=q.reshape(4,2).astype('float32');q=q[q[:,1].argsort()]
  q=np.vstack((q[:2][q[:2,0].argsort()],q[2:][q[2:,0].argsort()[::-1]]))
  yield q
def warp(a,q):
 return c.warpPerspective(a,c.getPerspectiveTransform(q,np.float32([[0,0],[95,0],[95,95],[0,95]])),(96,96))
if __name__=='__main__':
 out=[]
 for i in [0,5,10,15,19,32]:
  a=c.imread(str(i)+'.jpg')[720:1980,350:3400]
  for q in detect(a,i in (5,15,32)):out.append(warp(a,q))
 c.imwrite('check.jpg',np.hstack(out))
