import os,sys,subprocess,platform,datetime,json
from pathlib import Path
from verify import verify
import cv2,numpy,matplotlib,streamlit

base=Path(__file__).resolve().parent
data=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base/'PCBData'
if not data.is_dir():
    raise SystemExit('Missing PCBData. Run: python run_all.py "C:/path/to/PCBData"')
out=base/'runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
print('Output:',out,flush=True)
env=dict(os.environ,PYTHONUTF8='1',MPLBACKEND='Agg')
versions=dict(os=platform.platform(),python=sys.version,opencv=cv2.__version__,numpy=numpy.__version__,matplotlib=matplotlib.__version__,streamlit=streamlit.__version__)
(out/'environment.json').write_text(json.dumps(versions,indent=2),encoding='utf8')
for i,name in enumerate(('debug_and_split','run_experiments','stage3_v2_explore','stage4_final_eval','generate_figures'),1):
    print(f'[{i}/5] {name}',flush=True)
    cmd=[sys.executable,'-u',str(base/'pcb_baseline'/(name+'.py'))]
    if i<5:cmd.extend(['--data',str(data)])
    with open(out/f'stage{i}.log','w',encoding='utf8') as f:
        with subprocess.Popen(cmd,cwd=out,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as p:
            for line in p.stdout:
                f.write(line)
                print(line,end='',flush=True)
        if p.returncode:sys.exit(p.returncode)
verify(out)
print('DONE:',out)
