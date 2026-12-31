import psutil,sys,subprocess,time
from pathlib import Path
while any(psutil.pid_exists(pid) for pid in [2532,5784]):time.sleep(2)
assert len(Path('v3/pose/results.csv').read_text().splitlines())==11
subprocess.run([sys.executable,'launch.py','eval3','video3'],check=True)
