from pathlib import Path
import csv,subprocess,sys
root=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(root/"metrics.csv")))
best=min(rows,key=lambda r:float(r["val_loss"]))
print(rows[-1],best,flush=True)
assert len(rows)==100 or len(rows)-int(best["epoch"])>=20
with open(root/"comparison.log","w") as log:
    subprocess.run([sys.executable,"-u",str(root/"compare.py")],stdout=log,stderr=subprocess.STDOUT,check=True)
