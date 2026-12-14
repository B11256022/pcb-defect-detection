import os,sys,time,json,hashlib,platform,shutil
from pathlib import Path
from prepare import ROOT,rows,DATA
import torch,ultralytics,cv2
from ultralytics import YOLO
SEEDS=(42,43,44)
OUT=Path(os.environ.get('PCB_OUT',ROOT/'results')).resolve()
def yaml_for(smoke):
    if not smoke:return ROOT/'pcb.yaml'
    import yaml
    y=yaml.safe_load((ROOT/'pcb.yaml').read_text())
    for k,n in [('train',16),('val',8),('test',8)]:
        chosen=rows(k)[:n]
        (DATA/(k+'.txt')).write_text(''.join(str(DATA/'images'/k/(r['id']+'.jpg'))+'\n' for r in chosen))
        y[k]=k+'.txt'
    f=ROOT/'smoke.yaml'
    f.write_text(yaml.safe_dump(y))
    return f
def run(seed,smoke=False):
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError('Enable GPU in Colab before training.')
    if not smoke and seed not in SEEDS:raise ValueError(seed)
    path=ROOT/'yolov8n.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36':
        raise ValueError("Unexpected initial weights")
    out=(ROOT/'smoke_only' if smoke else OUT)
    dest=out/f'seed{seed}'
    done=dest/'finished.json'
    if done.exists() and (dest/'weights/best.pt').exists():
        print('Completed:',seed)
        return
    cfg=yaml_for(smoke)
    start=time.perf_counter()
    last=dest/'weights/last.pt'
    device='cpu' if smoke else 0
    if smoke:torch.set_num_threads(3)
    if last.exists() and not smoke:
        checkpoint=YOLO(last)
        if int(checkpoint.ckpt.get('epoch',-1))>=0:
            checkpoint.train(resume=True,device=device)
        else:
            raise RuntimeError('Last checkpoint already stripped. Check results.csv before restarting in a new output folder.')
    else:
        YOLO(path).train(data=str(cfg),epochs=1 if smoke else 30,imgsz=640,batch=2 if smoke else 8,
          workers=0 if smoke else 2,device=device,seed=seed,deterministic=True,optimizer='AdamW',
          lr0=.001,patience=0,close_mosaic=0 if smoke else 5,amp=False,project=str(out),name=dest.name,
          exist_ok=True,save=True,plots=True,cache=False,verbose=False)
    assert (dest/'weights/best.pt').is_file()
    info=dict(seed=seed,smoke=smoke,seconds_this_session=time.perf_counter()-start,python=platform.python_version(),torch=torch.__version__,
              ultralytics=ultralytics.__version__,cv2=cv2.__version__,device='cpu' if smoke else torch.cuda.get_device_name(0))
    done.write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':
    smoke='--smoke' in sys.argv
    for seed in ((42,) if smoke else SEEDS):run(seed,smoke)
