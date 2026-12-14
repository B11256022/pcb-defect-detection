"""Validate saved localization counts and aggregate scores without model weights."""
import csv, json
from pathlib import Path
from statistics import mean,stdev
from math import isclose
root=Path(__file__).resolve().parent/'evidence'
def rows(path):
    with open(path,encoding='utf-8-sig') as src:return list(csv.DictReader(src))
scores={}
for seed in (42,43,44):
    p=root/f'seed{seed}'
    assert json.loads((p/'finished.json').read_text())['smoke'] is False
    assert [int(r['epoch']) for r in rows(p/'results.csv')]==list(range(1,31))
    assert len(json.loads((p/'localization.json').read_text()))==500
    assert sum(int(r['gt']) for r in rows(p/'native_by_class.csv'))==3140
    for row in rows(p/'localization.csv'):
        t,f,n=[int(row[k]) for k in ('TP','FP','FN')]
        assert t+n==3140 and int(row['images'])==500
        v=2*t/(2*t+f+n)
        assert isclose(v,float(row['f1']))
        scores.setdefault((row['condition'],row['iou']),[]).append(v)
assert len(scores)==14
for r in rows(root/'compare.csv'):
    if r['method']=='YOLOv8n':
        vs=scores[(r['condition'],r['iou'])]
        assert len(vs)==3 and isclose(mean(vs),float(r['F1'])) and isclose(stdev(vs),float(r['F1_seed_sd']))
print('PASS: 3 seeds, 30 epochs, 500 images, 3140 boxes, 14 localization conditions')
