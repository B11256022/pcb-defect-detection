from pathlib import Path
import csv,hashlib,shutil,os
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'PCBData'
DATA=ROOT/'dataset'
NAMES=['open','short','mousebite','spur','spurious_copper','pin_hole']
VAL={'group44000','group50600','group77000'}
def save(file,rows):
    file=Path(file)
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read(file):
    with open(file,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def gt(row):
    return [tuple(map(int,l.split())) for l in (RAW/row['annotation']).read_text().splitlines() if l.strip()]
def img(path):
    a=cv2.imdecode(np.fromfile(str(path),np.uint8),0)
    assert a is not None and a.shape==(640,640),path
    return a
def rows(split):
    return [r for r in read(ROOT/'audit/splits.csv') if r['split']==split]
def prepare():
    hashes={}
    for r in read(ROOT/'dataset_sha256.csv'):
        a=ROOT/r['path']
        if not a.is_file() or hashlib.sha256(a.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Missing or changed: '+str(a))
        hashes[a]=r['sha256']
    seen=set()
    info=[]
    totals={s:np.zeros(6,dtype=int) for s in ('train','val','test')}
    sources={s:set() for s in totals}
    for file in ('trainval','test'):
        for line in (RAW/(file+'.txt')).read_text().splitlines():
            if not line.strip():continue
            p,ann=map(Path,line.split())
            name=p.stem
            assert name not in seen and Path(ann).stem==name
            seen.add(name)
            group=p.parts[0]
            s='test' if file=='test' else ('val' if group in VAL else 'train')
            pair=[p.with_name(name+'_'+k+'.jpg') for k in ('temp','test')]
            for v in pair:
                img(RAW/v)
                sources[s].add(hashes[RAW/v])
            row=dict(split=s,id=name,group=group,template=pair[0].as_posix(),image=pair[1].as_posix(),annotation=ann.as_posix())
            info.append(row)
            labels=[]
            for x,y,r,b,c in gt(row):
                assert 0<=x<r<=640 and 0<=y<b<=640 and 1<=c<=6
                totals[s][c-1]+=1
                a=np.array([(x+r)/2,(y+b)/2,r-x,b-y])/640
                label=str(c-1)+' '+' '.join(f'{v:.10f}' for v in a)
                u,v,w,h=np.array(label.split()[1:],float)*640
                assert np.allclose([u-w/2,v-h/2,u+w/2,v+h/2],[x,y,r,b],atol=1e-5,rtol=0)
                labels.append(label)
            assert labels and len(labels)==len(set(labels))
            for sub in ('images','labels'):(DATA/sub/s).mkdir(parents=True,exist_ok=True)
            (DATA/'labels'/s/(name+'.txt')).write_text('\n'.join(labels)+'\n')
            shutil.copyfile(RAW/pair[1],DATA/'images'/s/(name+'.jpg'))
    summary=[]
    for s,n in zip(totals,(800,200,500)):
        assert sum(r['split']==s for r in info)==n and min(totals[s])>0
        assert len(list((DATA/'images'/s).glob('*.jpg')))==n
        for other in totals:
            if other!=s:assert not sources[s]&sources[other]
        summary.append(dict(split=s,images=n,boxes=sum(totals[s]),**dict(zip(NAMES,totals[s]))))
    assert sum(totals['test'])==3140 and sum(totals['train']+totals['val'])==6873
    save(ROOT/'audit/splits.csv',info)
    save(ROOT/'audit/counts.csv',summary)
    for f in (DATA/'labels').glob('*.cache'):f.unlink()
    (ROOT/'pcb.yaml').write_text('path: "'+DATA.as_posix()+'"\ntrain: images/train\nval: images/val\ntest: images/test\nnames: '+str(NAMES)+'\n',encoding='utf8')
    panels=[]
    for c in range(1,7):
        row=next(r for r in info if r['split']=='train' and any(g[-1]==c for g in gt(r)))
        x,y,r,b,_=next(g for g in gt(row) if g[-1]==c)
        a=cv2.cvtColor(img(RAW/row['image']),cv2.COLOR_GRAY2BGR)
        cv2.rectangle(a,(x,y),(r-1,b-1),(48,200,255),2)
        l=max(0,min(448,(x+r)//2-96));t=max(0,min(448,(y+b)//2-96))
        p=cv2.resize(a[t:t+192,l:l+192],(320,320),interpolation=cv2.INTER_NEAREST)
        p=cv2.copyMakeBorder(p,42,0,0,0,cv2.BORDER_CONSTANT,value=(50,40,30))
        cv2.putText(p,f'{c-1} {NAMES[c-1]}  {row["id"]}',(7,27),0,.56,(255,255,255),1,cv2.LINE_AA)
        panels.append(p)
    cv2.imencode('.png',np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])]))[1].tofile(str(ROOT/'audit/classes.png'))
    print((ROOT/'audit/counts.csv').read_text(encoding='utf-8-sig'))
if __name__=='__main__':prepare()
