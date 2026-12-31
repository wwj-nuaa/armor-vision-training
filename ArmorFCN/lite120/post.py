from pathlib import Path
import time,subprocess,sys
while 'worker exit' not in Path('full.log').read_text():
    if 'Traceback' in Path('full.err').read_text():raise RuntimeError('full stopped')
    time.sleep(5)
time.sleep(4)
for s in ['replay.py','evaluate.py','quality.py','result.py']:
    subprocess.run([sys.executable,'-u',s,'final'],check=True)
print('DONE')
