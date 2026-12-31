from prep import *
rows=[]
for i in range(16,38):
 files=sorted(Path('digits').glob(f'*/*/{i:02}_*.jpg'))
 if files:
  rows.append(np.hstack([c.resize(c.imread(str(files[j])),(32,32)) for j in np.linspace(0,len(files)-1,6).astype(int)]))
c.imwrite('review.jpg',np.vstack(rows))
