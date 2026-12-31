from prep import *
rows=[]
for i in range(38):
 files=sorted(Path('v1/digits').glob(f'*/*/{i:02}_*.jpg'))
 if files:
  tiles=[c.resize(c.imread(str(files[j])),(44,44)) for j in np.linspace(0,len(files)-1,6).astype(int)]
  rows.append(np.hstack(tiles))
 else:rows.append(np.zeros((44,264,3),np.uint8))
c.imwrite('labels_preview.jpg',np.hstack([np.vstack(rows[:19]),np.vstack(rows[19:])]))
