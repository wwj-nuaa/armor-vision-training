from prep import *
import shutil
choices=Path('choices.txt').read_text().splitlines()
skip={choices[i] for i in [6,8,62,68,74,83,87,89,97,123,130,151,155,160,162,169,177,196,198,205,218,221,223,225,230,233,235]}
for file in Path('labels').glob('*/*.txt'):
 split=file.parent.name;rows=[]
 for k,line in enumerate(file.read_text().splitlines()):
  f=next(Path('digits',split).glob(f'*/{file.stem}_{k}.jpg'))
  if str(f) in skip:continue
  a=c.imread(str(f))[10:-10,12:-12];ch=a[:,:,0 if line[0]=='1' else 2]
  if ch[10:-10,10:-10].std()<24 or ch.std()<24 or np.percentile(ch,97)<165:continue
  rows.append(line)
  if ch.std()>32 and np.percentile(ch,97)>187:
   dst=Path('v1')/f;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dst)
 if rows:
  dst=Path('v1')/file;dst.parent.mkdir(exist_ok=True,parents=True);dst.write_text('\n'.join(rows))
  img=Path('images',split,file.stem+'.jpg');dst=Path('v1')/img;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(img,dst)
Path('armor.yaml').write_text('path: '+Path('v1').resolve().as_posix()+'\ntrain: images/train\nval: images/val\ntest: images/test\nkpt_shape: [4, 2]\nnames: [red, blue]\n',encoding='utf8')

