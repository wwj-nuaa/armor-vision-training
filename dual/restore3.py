from pathlib import Path
import hashlib,csv,shutil
rows=list(csv.DictReader(open('v3/original.csv',encoding='utf-8-sig')))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
p=Path('v3/recover/digits.pth')
print(digest(p))
assert digest(p)==rows[-1]['Hash']
shutil.copyfile(p,'v2/digits.pth')
for i,r in enumerate(rows):
 assert digest(r['Path'])==r['Hash']
 shutil.copyfile(r['Path'],'v3/recover/'+str(i)+Path(r['Path']).suffix)
print('4/4 verified')
