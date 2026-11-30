"""Disjoint training of RGB context and detector-only signed evidence heads."""
import argparse,hashlib,json,os
from pathlib import Path
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from acquire import HERE,guard
OUT=Path(os.environ.get('LEARNED_VIEW_FEATURES','/tmp/semantic-learned-view-features'))
CLASSES=('chair','sofa','toilet')
def box_iou(a,b):
    if not np.isfinite(a).all():return 0.
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);s=np.prod(np.maximum(hi-lo,0.))
    return float(s/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-s))
def data(part):
    guard(part)
    visits=json.loads((HERE/'registry.json').read_text())[part]
    emb=[];top=[];cnt=[];target=[];rect=[];gold=[];iou=[];missing=[]
    for v in visits:
        vid=v['video_id'];p=OUT/(vid+'.npz');q=OUT/(vid+'.reference.json')
        if p.is_file():
            with np.load(p) as d:
                e,t,c,tar,b=(d[k] for k in ('embedding','top','counts','target','box'))
            good=True
        else:
            e=np.zeros((3,512));t=c=np.zeros((3,91));tar=np.zeros((3,3,8));b=np.full((3,3,4),np.nan);good=False
        ann=json.loads(q.read_text()) if q.is_file() else [dict(gold={k:'indeterminate' for k in CLASSES},boxes={k:[] for k in CLASSES}) for _ in range(3)]
        gr=np.array([[{'negative':0,'positive':1,'indeterminate':-1}[f['gold'][cname]] for cname in CLASSES] for f in ann],int)
        io=np.array([[max([box_iou(b[i,j],a) for a in f['boxes'][cname]],default=0.) for j,cname in enumerate(CLASSES)] for i,f in enumerate(ann)])
        emb.append(e);top.append(t);cnt.append(c);target.append(tar);rect.append(b);gold.append(gr);iou.append(io);missing.extend([not good]*3)
    return dict(ids=[v['visit_id'] for v in visits],embedding=np.concatenate(emb),top=np.concatenate(top),counts=np.concatenate(cnt),
                target=np.concatenate(target),box=np.concatenate(rect),gold=np.concatenate(gold),iou=np.concatenate(iou),missing=np.array(missing))
def other(d,pca):
    return np.column_stack([d['top'],np.log1p(d['counts']),pca.transform(d['embedding'])])
def features(d,extras,j,kind):
    tar=d['target'][:,j]
    return np.column_stack([tar,extras]) if kind=='context' else tar
def fit_head(x,y):
    if not len(y) or len(np.unique(y))<2:return float((y.sum()+1)/(len(y)+2))
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=1500,solver='lbfgs',random_state=731576))
    tree=HistGradientBoostingClassifier(learning_rate=.07,max_iter=100,max_leaf_nodes=9,min_samples_leaf=25,l2_regularization=4,
                                        early_stopping=False,random_state=731576)
    return (lr.fit(x,y),tree.fit(x,y))
def predict_head(head,x):
    if isinstance(head,float):return np.full(len(x),head)
    return sum(h.predict_proba(x)[:,1] for h in head)*.5
def fit():
    d=data('training');ok=~d['missing']
    pca=PCA(n_components=24,svd_solver='full').fit(d['embedding'][ok]);extras=other(d,pca)
    params={'pca':pca,'heads':{},'blind':{},'phase':{}}
    for j,c in enumerate(CLASSES):
        has=np.isfinite(d['box'][:,j,0])&ok;pos=(d['gold'][:,j]==1)&(d['iou'][:,j]>=.5);neg=d['gold'][:,j]==0
        for kind in ('context','target'):
            x=features(d,extras,j,kind)
            params['heads'][(kind,j,'pos')]=fit_head(x[has],pos[has])
            params['heads'][(kind,j,'neg')]=fit_head(x[ok],neg[ok])
        params['blind'][j]=(1+neg[ok].sum())/(2+ok.sum())
        params['phase'][j]=[(1+neg[m].sum())/(2+m.sum()) for i in range(3) for m in [ok&(np.arange(len(ok))%3==i)]]
    joblib.dump(params,HERE/'observer.joblib',compress=3)
    print('training visits',len(d['ids']),'frame/class',int(d['gold'].size),'missing frames',int(d['missing'].sum()),flush=True)
def output(part):
    d=data(part);par=joblib.load(HERE/'observer.joblib');extra=other(d,par['pca']);n=len(d['embedding'])
    grades={k:np.zeros((n,3),int) for k in ('context','target','raw','blind','phase')};signs={k:np.zeros((n,3),int) for k in grades}
    for j in range(3):
        has=np.isfinite(d['box'][:,j,0])
        for kind in ('context','target'):
            x=features(d,extra,j,kind);p=predict_head(par['heads'][(kind,j,'pos')],x);p[~has]=-1.
            q=predict_head(par['heads'][(kind,j,'neg')],x)
            signs[kind][:,j]=p>q;grades[kind][:,j]=np.floor(1000*np.clip(np.maximum(p,q),0,1)).astype(int)
        s=d['target'][:,j,0];pos=(s>=.5)&has;signs['raw'][:,j]=pos
        grades['raw'][:,j]=np.floor(1000*np.where(pos,s,(1-s)*.5)).astype(int)
        grades['blind'][:,j]=int(np.floor(1000*par['blind'][j]))
        grades['phase'][:,j]=np.floor(1000*np.take(par['phase'][j],np.arange(n)%3)).astype(int)
    for k in grades:grades[k][d['missing']]=-1;signs[k][d['missing']]=-1
    visits=[]
    for i,vid in enumerate(d['ids']):
        sl=slice(i*3,i*3+3);visits.append(dict(visit_id=vid,gold=d['gold'][sl].tolist(),iou=d['iou'][sl].tolist(),
                                               channels={k:{'grade':grades[k][sl].tolist(),'sign':signs[k][sl].tolist()} for k in grades},
                                               missing=d['missing'][sl].tolist(),box=np.nan_to_num(d['box'][sl],nan=-1.).tolist()))
    (HERE/(part+'_values.jsonl')).write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in visits))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('fit','training','calibration','test'));a=p.parse_args()
    if a.action=='fit':fit()
    else:output(a.action)
