"""Update-or-duplicate summary for gen_tables.py (halves.json), from banks with .done_halves.

Recovered verbatim from the 2026-11-19 session that produced halves.json, saved as a file so it
can be rerun when new halves banks arrive (2026-11-30: MVTec AD, DAGM, BTech added).

    OUT=out/halves.json python3 paper/halves_json.py

Run from the repo root. bytes = state_bytes - 11.15 MB (one shared ResNet-18 stages 1-3 copy).
"""
import glob, os, json, numpy as np, collections
from sklearn.metrics import roc_auc_score
BB=11.15e6
rows=collections.defaultdict(list)
for done in glob.glob('runs/bank/*/resnet18/*/offset_*/.done_halves'):
    path=os.path.dirname(done); bench,_,fam,off=path.split('/')[-4:]
    meta=np.load(os.path.join(path,'meta.npz')); task=meta['test_task']; y=meta['test_label'].astype(int)
    for hp in sorted(glob.glob(os.path.join(path,'halves_*.npz'))):
        t=int(os.path.basename(hp)[7:9]); h=np.load(hp); full=np.load(os.path.join(path,f'expert_{t:02d}.npz'))
        yy=y[task==t]
        if len(np.unique(yy))<2: continue
        za=(h['A_test_scores']-h['A_cal_scores'].mean())/(h['A_cal_scores'].std()+1e-8)
        zb=(h['B_test_scores']-h['B_cal_scores'].mean())/(h['B_cal_scores'].std()+1e-8)
        a_upd=roc_auc_score(yy, full['test_scores'][task==t]); a_min=roc_auc_score(yy,np.minimum(za,zb))
        a_half=0.5*(roc_auc_score(yy,za)+roc_auc_score(yy,zb))
        ratio=(float(full['state_bytes'])-BB)/(float(h['A_state_bytes'])+float(h['B_state_bytes'])-2*BB)
        rows[(bench,fam)].append((a_upd,a_min,a_half,ratio))
res={}
for (b,f),r in rows.items():
    a=np.array(r); best=np.maximum(a[:,1],a[:,2]); pa=a[:,0]>=best-0.005
    res[f'{b}|{f}']=dict(n=len(a),upd=a[:,0].mean(),dup=a[:,1].mean(),half=a[:,2].mean(),ratio=a[:,3].mean(),pass_auc=pa.mean(),pass_both=(pa&(a[:,3]<=0.6)).mean())
json.dump(res,open(os.environ['OUT'],'w'),indent=1)
print(json.dumps(res,indent=0)[:600])
