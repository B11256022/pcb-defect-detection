from evaluate import *
def finish():
    aggregate()
    details=read(OUT/'summary.csv')
    compare=[]
    for r in read(ROOT/'audit/baseline.csv'):
        compare.append(dict(method=r['method'],images=r['images'],condition=r['condition'],iou=r['iou'],precision=r['precision'],recall=r['recall'],F1=r['f1'],F1_seed_sd=''))
        if r['method']=='V2':
            stats={v['metric']:v for v in details if v['report']=='localization' and v['condition']==r['condition']+'/'+r['iou']}
            compare.append(dict(method='YOLOv8n',images=500,condition=r['condition'],iou=r['iou'],precision=stats['precision']['mean'],recall=stats['recall']['mean'],F1=stats['f1']['mean'],F1_seed_sd=stats['f1']['sample_sd']))
    save(OUT/'compare.csv',compare)
    for n in ['core','prepare','metrics','evaluate','fetch','train','extra','summary']:
        (OUT/'code').mkdir(exist_ok=True)
        shutil.copyfile(ROOT/(n+'.py'),OUT/'code'/(n+'.py'))
    shutil.copytree(ROOT/'audit',OUT/'audit',dirs_exist_ok=True)
    for name in ('DeepPCB_LICENSE.txt','dataset_sha256.csv','pcb.yaml'):
        shutil.copyfile(ROOT/name,OUT/name)
    import platform
    (OUT/'hardware.txt').write_text(platform.platform()+'\n'+platform.processor()+'\n'+
         ('\n'.join(z for z in Path('/proc/cpuinfo').read_text().splitlines() if z.startswith('model name'))[:150] if Path('/proc/cpuinfo').exists() else '')+'\n'+torch.__version__)
    print('Summary:',OUT/'compare.csv')
if __name__=='__main__':finish()
