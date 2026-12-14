"""Lock operating point on validation only, then score the official test split."""
from train import *
from metrics import *
import torch
def raw_pred(net,rs,condition,device):
    # Use the very same decoded gray pixels for V2 and YOLO localization.
    predictions=[]
    for i in range(0,len(rs),8):
        batch=rs[i:i+8]
        xs=[cv2.cvtColor(degrade(img(RAW/r['image']),condition,r['id']),cv2.COLOR_GRAY2BGR) for r in batch]
        out=net.predict(xs,conf=.01,iou=.7,agnostic_nms=True,max_det=300,imgsz=640,device=device,verbose=False)
        for o in out:predictions.append(o.boxes.data.cpu().numpy().tolist())
    assert len(predictions)==len(rs)
    return predictions
def filtered(pred,rs,conf):
    return [([p[:4] for p in ps if p[4]>=conf],gt(r)) for ps,r in zip(pred,rs)]
def evaluate(seed,smoke=False):
    folder=(ROOT/'smoke_only' if smoke else OUT)/f'seed{seed}'
    assert json.loads((folder/'finished.json').read_text())['smoke']==smoke
    weights=folder/'weights/best.pt'
    val=rows('val');test=rows('test')
    if smoke:val,test=val[:8],test[:8]
    device='cpu' if smoke or not torch.cuda.is_available() else 0
    net=YOLO(weights)
    assert list(net.names.values())==NAMES
    pred=raw_pred(net,val,'clean',device)
    grid=[]
    for x in [.01]+[i/100 for i in range(5,96,5)]:
        grid.append(dict(conf=x,**score(filtered(pred,val,x),.5)))
    save(folder/'validation_thresholds.csv',grid)
    conf=max(grid,key=lambda z:(z['f1'],z['conf']))['conf']
    print('Validation-selected confidence',conf,flush=True)
    results=[]
    for mode in CONDITIONS:
        pred=raw_pred(net,test,mode,device)
        pairs=filtered(pred,test,conf)
        results+=report('YOLOv8n',mode,pairs)
        if mode=='clean':
            (folder/'localization.json').write_text(json.dumps(dict(zip([r['id'] for r in test],pred))))
            hits=np.zeros(6);totals=np.zeros(6)
            examples=[]
            for r,(boxes,truth) in zip(test,pairs):
                tp,fp,fn,up,ug=match_one_to_one(boxes,truth,.5)
                for j,g in enumerate(truth):
                    hits[g[4]-1]+=int(j in ug);totals[g[4]-1]+=1
                examples.append((fp+fn,r,boxes,truth,up,ug,tp,fp,fn))
            save(folder/'localization_by_gt_class.csv',[dict(label=NAMES[i],gt=int(totals[i]),hits=int(hits[i]),recall=hits[i]/totals[i] if totals[i] else '') for i in range(6)])
            for typ,choose in [('few_errors',min),('many_errors',max)]:
                _,r,boxes,truth,up,ug,tp,fp,fn=choose(examples,key=lambda v:v[0])
                a=cv2.cvtColor(img(RAW/r['image']),cv2.COLOR_GRAY2BGR)
                b,c=a.copy(),a.copy()
                for j,g in enumerate(truth):cv2.rectangle(b,g[:2],g[2:4],(255,180,0) if j in ug else (0,220,255),2)
                for j,p in enumerate(boxes):cv2.rectangle(c,tuple(map(round,p[:2])),tuple(map(round,p[2:4])),(0,200,0) if j in up else (0,0,255),2)
                combined=cv2.copyMakeBorder(np.hstack([a,b,c]),55,0,0,0,cv2.BORDER_CONSTANT,value=(40,40,40))
                cv2.putText(combined,f'{r["id"]}   input                       GT: blue / FN: yellow                 prediction: TP green / FP red      TP {tp} FP {fp} FN {fn}',(15,35),0,.8,(255,255,255),2)
                cv2.imencode('.png',combined)[1].tofile(str(folder/(typ+'.png')))
    save(folder/'localization.csv',results)
    # Separate class-aware validation. Do not apply the localization threshold.
    metrics=YOLO(weights).val(data=str(yaml_for(smoke)),split='test',imgsz=640,batch=4 if smoke else 8,
        device=device,workers=0,conf=.001,iou=.7,agnostic_nms=False,plots=True,
        project=str(folder),name='six_class',exist_ok=True,verbose=False)
    assert int(sum(metrics.nt_per_class))==sum(len(gt(r)) for r in test)
    box=metrics.box
    save(folder/'native.csv',[dict(seed=seed,mAP50=box.map50,mAP50_95=box.map,precision=box.mp,recall=box.mr,weight_MB=weights.stat().st_size/1e6)])
    data=[]
    for i,name in enumerate(NAMES):
        ix=list(box.ap_class_index)
        vals=box.class_result(ix.index(i)) if i in ix else [0]*4
        data.append(dict(label=name,gt=int(metrics.nt_per_class[i]),precision=vals[0],recall=vals[1],AP50=vals[2],AP50_95=vals[3]))
    save(folder/'native_by_class.csv',data)
    return conf

def bench(seed,smoke=False):
    folder=(ROOT/'smoke_only' if smoke else OUT)/f'seed{seed}'
    grid=read(folder/'validation_thresholds.csv')
    conf=float(max(grid,key=lambda z:(float(z['f1']),float(z['conf'])))['conf'])
    net=YOLO(folder/'weights/best.pt')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    pairs=[(img(RAW/r['template']),img(RAW/r['image'])) for r in rows('test')[:3 if smoke else 100]]
    result=[]
    for method in ('V2','YOLOv8n'):
        def infer(a,b):
            if method=='V2':return process(a,b)[0]
            x=cv2.cvtColor(b,cv2.COLOR_GRAY2BGR)
            return net.predict(x,conf=conf,device='cpu',agnostic_nms=True,iou=.7,imgsz=640,verbose=False)[0].boxes.xyxy.tolist()
        for a,b in pairs[:5]:infer(a,b)
        for repeat in range(3):
            start=perf_counter()
            for a,b in pairs:infer(a,b)
            elapsed=perf_counter()-start
            result.append(dict(method=method,seed=seed,repeat=repeat+1,images=len(pairs),ms=elapsed*1000/len(pairs),FPS=len(pairs)/elapsed,device='CPU',torch_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads()))
    save(folder/'cpu.csv',result)
    return result
def aggregate():
    table=[]
    for file,keys,fields in [('native',[],['mAP50','mAP50_95','precision','recall','weight_MB']),
        ('localization',['condition','iou'],['precision','recall','f1','TP','FP','FN']),
        ('native_by_class',['label'],['AP50','AP50_95','precision','recall']),
        ('localization_by_gt_class',['label'],['recall'])]:
        sets=[read(OUT/f'seed{s}'/(file+'.csv')) for s in SEEDS]
        for i,row in enumerate(sets[0]):
            ident='/'.join(row[k] for k in keys)
            assert all('/'.join(d[i][k] for k in keys)==ident for d in sets)
            for field in fields:
                v=[float(d[i][field]) for d in sets]
                table.append(dict(report=file,condition=ident,metric=field,seed42=v[0],seed43=v[1],seed44=v[2],mean=mean(v),sample_sd=stdev(v)))
    save(OUT/'summary.csv',table)
    speeds=[]
    for method in ('V2','YOLOv8n'):
        for field in ('ms','FPS'):
            values=[mean(float(v[field]) for v in read(OUT/f'seed{s}/cpu.csv') if v['method']==method) for s in SEEDS]
            speeds.append(dict(method=method,metric=field,mean=mean(values),sd_across_three_session_means=stdev(values)))
    save(OUT/'speed.csv',speeds)
if __name__=='__main__':
    smoke='--smoke' in sys.argv
    for seed in ((42,) if smoke else SEEDS):
        evaluate(seed,smoke)
        bench(seed,smoke)
    if not smoke:aggregate()
