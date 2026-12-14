from prepare import *
from core import match_one_to_one,process
from time import perf_counter
from statistics import mean,stdev
CONDITIONS=['clean','light70','light130','blur2','noise42','noise43','noise44']
def degrade(a,condition,key):
    if condition=='clean':return a
    if condition=='blur2':return cv2.GaussianBlur(a,(0,0),2.0)
    if condition.startswith('noise'):
        rng=np.random.default_rng([int(condition[-2:]),int(key)])
        return np.clip(np.rint(a+rng.normal(0,10,a.shape)),0,255).astype('uint8')
    return cv2.convertScaleAbs(a,alpha=int(condition[5:])/100)
def score(items,threshold=.33):
    t=f=n=0
    for pred,truth in items:
        a,b,c,_,_=match_one_to_one(pred,truth,threshold)
        t+=a;f+=b;n+=c
    return dict(TP=t,FP=f,FN=n,precision=t/max(t+f,1),recall=t/max(t+n,1),f1=2*t/max(2*t+f+n,1))
def report(model,condition,items):
    return [dict(method=model,condition=condition,iou=th,images=len(items),**score(items,th)) for th in (.33,.5)]
def baseline():
    cv2.setNumThreads(1)
    configs={'E1':('off',40,0,10,0,0,0),'V1':('off',30,5,30,0,0,10),'V2':()}
    ablation={'V2':{},'no_radius':{'radius':0},'no_morph':{'k':0},'no_merge':{'gap':0},'no_alignment':{'mode':'off'},'no_pad':{'pad':0}}
    dev={k:[] for k in ablation}
    for i,r in enumerate(rows('train')+rows('val')):
        a,b=img(RAW/r['template']),img(RAW/r['image'])
        for k,cfg in ablation.items():dev[k].append((process(a,b,**cfg)[0],gt(r)))
        if i%100==0:print('dev',i,flush=True)
    save(ROOT/'audit/ablation.csv',[row for k,items in dev.items() for row in report(k,'trainval',items)])
    result=[]
    for condition in CONDITIONS:
        cache={k:[] for k in (configs if condition=='clean' else ['V2'])}
        for r in rows('test'):
            a,b=img(RAW/r['template']),degrade(img(RAW/r['image']),condition,r['id'])
            for k in cache:cache[k].append((process(a,b,*configs[k])[0],gt(r)))
        for k,items in cache.items():result+=report(k,condition,items)
        print(condition,result[-2:],flush=True)
        save(ROOT/'audit/baseline.csv',result)
    assert [result[4][k] for k in ('TP','FP','FN')]==[2746,287,394]
if __name__=='__main__':baseline()
