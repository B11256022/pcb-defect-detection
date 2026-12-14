from metrics import *
def main():
    rows0=rows('test')
    for key in ('20085291','44000058'):
        item=next(r for r in rows0 if r['id']==key)
        a=img(RAW/item['template'])
        b=img(RAW/item['image'])
        gtbox=gt(item)
        panels=[]
        for mode in ('clean','light70','light130','blur2','noise42'):
            xx=degrade(b,mode,key)
            pred,diff,raw,mask,*_=process(a,xx)
            tp,fp,fn,up,ug=match_one_to_one(pred,gtbox,.33)
            ov=cv2.cvtColor(xx,cv2.COLOR_GRAY2BGR)
            for j,(x,y,r,h,c) in enumerate(gtbox):cv2.rectangle(ov,(x,y),(r-1,h-1),(255,160,0) if j in ug else (0,215,255),4)
            for j,(x,y,r,h) in enumerate(pred):cv2.rectangle(ov,(x,y),(r-1,h-1),(30,180,0) if j in up else (0,0,255),2)
            out=np.hstack([cv2.cvtColor(z,cv2.COLOR_GRAY2BGR) for z in (xx,diff,mask)]+[ov])
            out=cv2.resize(out,(1440,360),interpolation=cv2.INTER_AREA)
            out=cv2.copyMakeBorder(out,38,0,0,0,cv2.BORDER_CONSTANT,value=(47,35,25))
            for j,txt in enumerate([key+'  '+mode,'Absolute difference','OC mask',f'TP {tp}   FP {fp}   FN {fn}']):
                cv2.putText(out,txt,(10+j*360,26),0,.65,(255,255,255),1,cv2.LINE_AA)
            panels.append(out)
        cv2.imencode('.png',np.vstack(panels))[1].tofile(str(ROOT/f'audit/example_{key}.png'))
    all_rows=read(ROOT/'audit/baseline.csv')
    assert len(all_rows)==18
    for r in all_rows+read(ROOT/'audit/ablation.csv'):
        t,f,n=[int(r[k]) for k in ('TP','FP','FN')]
        assert abs(float(r['f1'])-2*t/(2*t+f+n))<1e-8
        assert t+n==(3140 if r['condition']!='trainval' else 6873)
    notes=[]
    for threshold in ['0.33','0.5']:
        v=[r for r in all_rows if r['method']=='V2' and r['iou']==threshold]
        ref=float(v[0]['f1'])
        for mode in ['clean','light70','light130','blur2','noise']:
            vals=[float(r['f1']) for r in v if r['condition'].startswith(mode)]
            notes.append(dict(condition=mode,iou=threshold,repeats=len(vals),F1=mean(vals),change_pp=100*(mean(vals)-ref),sample_sd=stdev(vals) if len(vals)>1 else ''))
    save(ROOT/'audit/robustness.csv',notes)
if __name__=='__main__':main()
