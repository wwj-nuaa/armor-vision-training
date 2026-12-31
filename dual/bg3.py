from lighting import *
import lighting,eval2,eval3
mods=[lighting,eval2,eval3]
torch.set_num_threads(3)
with open('v3/background.csv','w',encoding='utf-8-sig',newline='') as out:
 w=csv.writer(out);w.writerow(['frame','condition','V1','V2','V3'])
 for p in sorted(Path('v1/images/test').glob('*.jpg')):
  a=c.imread(str(p));h,width=a.shape[:2]
  x=np.mean([float(l.split()[1]) for l in Path('v1/labels/test',p.stem+'.txt').read_text().splitlines()])
  scene=a[:,:480] if x>=.5 else a[:,-480:]
  scene=np.ascontiguousarray(scene)
  scene=c.copyMakeBorder(scene,0,0,570,570,c.BORDER_CONSTANT,value=(90,90,90))
  for k in range(8):
   b=alter(scene,k,(810,345),int(p.stem[-3:])*.17,3000+int(p.stem.replace('_','')))
   counts=[len(m.run(b)) for m in mods];w.writerow([p.stem,k,*counts])
   if sum(counts):c.imwrite('v3/bg_'+p.stem+'_'+str(k)+'.jpg',b)
  out.flush()

