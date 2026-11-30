"""Seal the independently fitted observation model and every deployed decision before native test collection."""
from pathlib import Path
import argparse,datetime,json
from records import bank,HERE
from planning import get_roots,solve,expand_masked
from search import solve_pouct
from evaluate import summarise
import sys
sys.path.insert(0,str(HERE))
from collect import dump,sha,ROOT,verify
def main():
    verify('fit')
    assert not any((HERE/x).exists() for x in ('test_raw','online_raw','evaluation_lock.json'))
    raw=bank('fit',36);out={};detail={}
    for p in (.875,.5):
        out[str(p)]={};detail[str(p)]={}
        for ctr in ('signed','forecast'):
            roots=get_roots(raw,p,ctr)
            for method in ('exact','no_side','blind_side','info_item','info_full','exposure'):
                plan,d=solve(roots,method);out[str(p)][method+'_'+ctr]=plan
                if method=='exact':detail[str(p)][ctr]={k:v for k,v in d.items() if len(k.split('/'))==2}
            for public,mode,masked in [('masked_side','exact',True),('forced_masked','force_side',True),('forced_side','force_side',False)]:
                planner,unused=solve(get_roots(raw,p,ctr,masked),mode);out[str(p)][public+'_'+ctr]=expand_masked(planner) if masked else planner
            for n in (512,4096):out[str(p)]['pouct'+str(n)+'_'+ctr]=solve_pouct(roots,n)
    dump(HERE/'plans.json',out);dump(HERE/'calibration.json',dict(histories=detail,summary=summarise(raw,out)));(HERE/'fit_records.json').write_text(json.dumps(raw,separators=(',',':'))+'\n')
    paths=[HERE/n for n in ('acquisition_lock.json','fit.py','records.py','planning.py','search.py','evaluate.py','plans.json','fit_records.json','calibration.json','EVALUATION_ADDENDUM.md')]
    wheel=next((HERE.parent/'online_inspection_planner/vendor').glob('pomdp_py-*.whl'));paths.append(wheel)
    dump(HERE/'evaluation_lock.json',dict(files={str(k.relative_to(ROOT)):sha(k) for k in paths},utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
if __name__=='__main__':main()
