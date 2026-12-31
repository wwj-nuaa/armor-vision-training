import sys
sys.argv.append('all')
import runpy
runpy.run_path('demo.py',run_name='__main__')
