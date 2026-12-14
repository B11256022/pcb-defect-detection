"""Check the experiment outputs, including per-class, group and FN counts."""
from pathlib import Path
import csv
import sys

def read(path):
    with open(path,encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def verify(root):
    a,b,c,d=[root/x for x in ("stage1_audit","stage2_experiments","stage3_v2_explore","stage4_final")]
    train,test=[set((a/"splits"/f"official_{k}_ids.txt").read_text().splitlines()) for k in ("trainval","test")]
    assert len(train)==1000 and len(test)==500 and train.isdisjoint(test)
    assert len(list((a/'debug_panels').glob('*.png')))==5
    assert len(read(a/'trainval_gt_diagnostics.csv'))==6873
    assert sum(int(r['pixel_count']) for r in read(c/'trainval_diff_histogram.csv'))==409600000
    for path,expected,gt,detail in [
        (b/'trainval_summary.csv',23,6873,b/'trainval_class_recall.csv'),
        (c/'trainval_v2_ablation.csv',20,6873,c/'trainval_v2_class_recall.csv'),
        (c/'pad_sensitivity.csv',6,6873,None),
        (d/'test_comparison_summary.csv',3,3140,d/'test_comparison_class_recall.csv'),
        (d/'synthetic_registration_benchmark.csv',5,583,None),
        (d/'v2_by_subset.csv',2,None,None),(d/'v2_by_group.csv',11,None,None)]:
        rows=read(path)
        assert len(rows)==expected,path
        for row in rows:
            t,f,n=[int(row[k]) for k in ('TP','FP','FN')]
            assert t+n==(gt or int(row["gt_boxes"]))
            assert t+f==int(row.get('pred_boxes',t+f))
            for k,x in zip(('precision','recall','f1'),(t/(t+f),t/(t+n),2*t/(2*t+f+n))):
                assert abs(float(row[k])-x)<0.00000051,(path,k)
            if detail:
                key=next(iter(row))
                parts=[v for v in read(detail) if v[key]==row[key]]
                assert len(parts)==6 and sum(int(v['matched']) for v in parts)==t
                assert sum(int(v.get("gt",v.get("gt_boxes"))) for v in parts)==gt
                for v in parts:
                    assert abs(int(v['matched'])/int(v.get("gt",v.get("gt_boxes")))-float(v['recall']))<0.00000051
    final=read(d/'test_comparison_summary.csv')[-1]
    for filename in ('v2_per_image','v2_by_group','v2_by_subset'):
        rows=read(d/(filename+'.csv'))
        for k in ('TP','FP','FN'):
            assert sum(int(v[k]) for v in rows)==int(final[k])
    assert {v['image_id'] for v in read(d/'v2_per_image.csv')}==test
    fn=read(d/'v2_fn_failure_taxonomy.csv')
    assert len(fn)==int(final['FN'])==sum(int(v['FN']) for v in read(d/'v2_fn_by_class.csv'))
    assert all((float(v['best_pred_iou'])>=.33)==(v['reason']=='matching_conflict') for v in fn)
    pad=read(c/'pad_sensitivity.csv')
    assert [int(v['pad']) for v in pad]==[0,6,8,10,12,14]
    assert all(pad[3][k]==read(c/'trainval_v2_ablation.csv')[-2][k] for k in ('TP','FP','FN'))
    assert len(list((root/'final_figures').glob('fig*.png')))==7
    print('PASS | V2 TP/FP/FN =',final['TP'],final['FP'],final['FN'],'| F1 =',format(float(final['f1']),'.2%'))
if __name__=='__main__':
    verify(Path(sys.argv[1] if len(sys.argv)>1 else 'reference'))
