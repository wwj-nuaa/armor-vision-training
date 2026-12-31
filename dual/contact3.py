from prep import *
for j in range(1,4):
 files=sorted(Path('v3/audit'+str(j)).glob('*.jpg'))
 if not files:continue
 print(j,len(files))
 rows=[]
 for i,f in enumerate(files):
  a=c.resize(c.imread(str(f)),(68,68));c.putText(a,str(i),(1,12),0,.39,(0,255,255),1);rows.append(a)
 rows.extend([np.zeros((68,68,3),np.uint8)]*((-len(rows))%12))
 c.imwrite('v3/a'+str(j)+'.jpg',np.vstack([np.hstack(rows[i:i+12]) for i in range(0,len(rows),12)]))
