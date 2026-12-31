import psutil,sys,subprocess,time
from pathlib import Path
while psutil.pid_exists(2384):time.sleep(3)
assert len(Path('v2/pose/results.csv').read_text().splitlines())==9
subprocess.run([sys.executable,'launch.py','eval2','video2'],check=True)
