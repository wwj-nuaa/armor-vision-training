from pathlib import Path
import time,subprocess,sys
here=Path(__file__).resolve().parent
while not all((here/p).exists() for p in ['S.onnx','Lite.onnx']):
    if 'Traceback' in (here/'fit.err').read_text(errors='ignore'):raise RuntimeError('see fit.err')
    time.sleep(5)
time.sleep(6)
subprocess.run([sys.executable,'-u',str(here/'compare22.py')],check=True)
print('DONE')
