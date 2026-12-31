import sys,subprocess
for name in sys.argv[1:]:
 with open(name+'.log','w') as f:print(subprocess.Popen([sys.executable,'-u',name+'.py'],stdout=f,stderr=f,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW).pid)
