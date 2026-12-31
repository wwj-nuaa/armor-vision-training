from pathlib import Path
import time,subprocess,sys,psutil
while psutil.pid_exists(16940):
 if len(Path('build.log').read_text().splitlines())>=38:break
 time.sleep(3)
assert Path('build.log').read_text().splitlines()[-1].startswith('37 ')
subprocess.run([sys.executable,'clean.py'],check=True)
for split in ['train','val','test']:
 print(split,*[len(list(Path('v1',d,split).rglob('*.jpg'))) for d in ('images','digits')],flush=True)
subprocess.run([sys.executable,'launch.py','classify','pose'],check=True)
