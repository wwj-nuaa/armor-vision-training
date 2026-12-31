import subprocess,sys,time
from pathlib import Path
while not Path('deps/nncf').exists():
    if 'ERROR:' in Path('pip.err').read_text(errors='ignore'):raise RuntimeError('pip')
    time.sleep(2)
time.sleep(2)
subprocess.run([sys.executable,'-u','quant.py'],check=True)
