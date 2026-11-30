"""Use the previous unchanged geometric acceptance test on new session-2/session-3 pairs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json,sys
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'revisit_opportunity'))
import registration as engine

def one(job):
    oldkey,newkey,old,new,tar=job;sift=engine.cv2.SIFT_create(nfeatures=650)
    with Path(tar).open('rb') as f:
        O=[engine.features(f,p,sift) for p in old['packets']]
        N=[engine.features(f,p,sift) for p in new['packets']]
    w=np.zeros((len(O),len(N)));vals={}
    for i,u in enumerate(O):
        for j,v in enumerate(N):
            m=engine.accepted(u,v)
            if m:
                w[i,j]=10000+min(300,m['fit_n']+m['audit_n'])-m['translation_m'];vals[i,j]=m
    matches=[]
    if w.size:
        ii,jj=linear_sum_assignment(w,maximize=True)
        for i,j in zip(ii,jj):
            if not w[i,j]:continue
            elapsed=(new['packets'][j]['time']-old['packets'][i]['time'])/1e7
            if elapsed<3600:continue
            m=vals[i,j]
            matches.append(dict(old_record=oldkey,new_record=newkey,old_i=int(i),new_i=int(j),room=old['room'],elapsed_s=elapsed,translation_m=m['translation_m'],rotation_deg=m['rotation_deg'],heldout_median_error_m=m['heldout_median_error_m']))
    return dict(record=oldkey,compared=len(O)*len(N),accepted_edges=len(vals),matches=matches)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('index',type=Path);p.add_argument('tar',type=Path);args=p.parse_args()
    index=json.loads(args.index.read_text());jobs=[]
    for k,v in sorted(index.items()):
        if v['session']=='2' and '3'+k[1:] in index:jobs.append((k,'3'+k[1:],v,index['3'+k[1:]],args.tar))
    with ProcessPoolExecutor(max_workers=12) as pool:results=list(pool.map(one,jobs))
    (ROOT/'registration.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
