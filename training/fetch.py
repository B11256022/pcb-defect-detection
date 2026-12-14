"""Download a pinned official snapshot and verify all 4,503 files."""
from prepare import *
import urllib.request,zipfile,time
REV='08e98c4db5922613fb97176eb3d6497d48260cb1'
def fetch(url,path):
    if path.is_file():return
    tmp=path.with_suffix('.tmp')
    for i in range(3):
        try:
            with urllib.request.urlopen(url,timeout=120) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f)
            tmp.replace(path)
            return
        except Exception:
            if i==2: raise
            time.sleep(2**i)
def download():
    if not (RAW/'trainval.txt').exists() or not (ROOT/'dataset_sha256.csv').exists():
        archive=ROOT/'DeepPCB.zip'
        fetch('https://codeload.github.com/tangsanli5201/DeepPCB/zip/'+REV,archive)
        hashes=[]
        with zipfile.ZipFile(archive) as z:
            prefix='DeepPCB-'+REV+'/'
            assert z.comment.decode()==REV
            members=sorted(i for i in z.namelist() if i.startswith(prefix+'PCBData/') and not i.endswith('/'))
            assert len(members)==4503
            for key in members:
                rel=key[len(prefix):]
                target=(ROOT/rel).resolve()
                assert target.is_relative_to(RAW)
                b=z.read(key)
                hashes.append(dict(path=rel,sha256=hashlib.sha256(b).hexdigest()))
                target.parent.mkdir(exist_ok=True,parents=True)
                target.write_bytes(b)
            (ROOT/'DeepPCB_LICENSE.txt').write_bytes(z.read(prefix+'LICENSE'))
        save(ROOT/'dataset_sha256.csv',hashes)
    if hashlib.sha256((ROOT/'dataset_sha256.csv').read_bytes()).hexdigest()!='86863d43a40a5e22fe60e81ae0a44bdc0374ec474d9b5fdf585182f6f0916995':
        raise ValueError('DeepPCB snapshot mismatch')
    fetch('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt',ROOT/'yolov8n.pt')
    prepare()
if __name__=='__main__':download()
