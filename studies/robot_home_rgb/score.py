"""Separate test decisions from scored truth and camera provenance."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from policy import (HERE,TRAIN,UNKNOWN,available,bin_score,execute,field_summary,load_rows,
                    observed_state,outcome,sha,state_key,terminal_cost,threshold_run,validate_lock)
from observations import NAMES

def section(rows,receipts):
    counts=Counter(r['status'] for r in receipts)
    gold=Counter(r['truth'] for r in receipts)
    reads=Counter(len(r['path']) for r in receipts)
    reports=Counter('yes' if r['action'].startswith('yes') or r['action']=='uncited_yes' else r['action'] for r in receipts)
    risk=Counter()
    for r in receipts:
        if r['truth']=='I' or r['action']==UNKNOWN:continue
        risk['determinate_reports']+=1
        if r['status']=='wrong':
            risk['false_positive' if r['truth']=='N' else 'false_negative']+=1
        if r['status']=='coincidental':risk['unsupported_correct']+=1
    n=len(receipts);out={'n':n,'gold':dict(gold),'report':dict(reports),'status':dict(counts),'reads':dict(reads),'risk':dict(risk)}
    out['mean_reads']=sum(int(k)*v for k,v in reads.items())/n
    out['positive_leaving_unread']=sum(r['action'].startswith('yes') and len(r['path'])<4 for r in receipts)
    out['supported_positive_leaving_unread']=sum(r['action'].startswith('yes') and r['status']=='supported' and len(r['path'])<4 for r in receipts)
    named=[]
    for price in (10,20,40):
        for level,status in [('30','status'),('50','strict_status')]:
            name=f'loss_iou{level}_p{price}'
            out[name]=sum(len(r['path'])+terminal_cost(r[status],price) for r in receipts)/n
            named.append(name)
    out['ordinary_loss_iou30_p20']=sum(len(r['path'])+terminal_cost(r['status'],20,True) for r in receipts)/n
    out['determinate_report_fraction']=risk['determinate_reports']/(gold['P']+gold['N']) if gold['P']+gold['N'] else None
    out['issued_error_fraction']=counts['wrong']/risk['determinate_reports'] if risk['determinate_reports'] else None
    out['issued_supported_fraction']=counts['supported']/risk['determinate_reports'] if risk['determinate_reports'] else None
    options=defaultdict(Counter)
    for r in receipts:
        seen=[]
        for j in r['path']:
            options[','.join(map(str,sorted(seen)))][j]+=1
            seen.append(j)
    out['sets_buying_different_next_cameras']={k:dict(v) for k,v in options.items() if len(v)>1}
    return out

def inspect(row,rule,name):
    if name=='threshold':return threshold_run(row,rule['order'],rule['threshold'])
    if name=='unknown':return UNKNOWN,[]
    return execute(row,rule['table'])

def score(path,index,output,cases):
    validate_lock()
    rows=load_rows(path)
    rule=json.loads((HERE/'fit.json').read_text())['policies'];rule['unknown']={}
    assert {r['home'] for r in rows}==set(NAMES)-set(TRAIN)
    source=json.loads(index.read_text())
    def key(r):return r['recording'],r['block']
    expected={key(g):g for g in source['groups'] if g['home'] not in TRAIN}
    assert len(rows)==len(expected) and len({key(r) for r in rows})==len(expected)
    for row in rows:
        assert row['anchor']==expected[key(row)]['anchor'] and [v['id'] for v in row['views']]==[v[0] for v in expected[key(row)]['views']]
    answer={'input_sha256':sha(path),'fit_sha256':sha(HERE/'fit.json'),'test_source_counts':{},'policies':{}}
    byhome=defaultdict(Counter)
    for rec,stats in source['recordings'].items():
        home=Path(rec).parent.name.split('-')[0]
        if home not in TRAIN:byhome[home].update(stats);byhome[home]['recordings']+=1
    for home,counts in sorted(byhome.items()):answer['test_source_counts'][home]=dict(counts)
    skew=np.array([(max(v['stamp'] for v in r['views'])-min(v['stamp'] for v in r['views']))*1e-7 for r in rows])
    answer['native_skew_seconds']={str(q):float(np.quantile(skew,q)) for q in (0,.5,.95,1)}
    rows_out=[]
    for name,policy in rule.items():
        detail=[]
        for row in rows:
            a,path_=inspect(row,policy,name)
            t,_=field_summary(row)
            detail.append(dict(home=row['home'],recording=row['recording'],block=row['block'],action=a,path=path_,truth=t,
                               status=outcome(row,a,path_),strict_status=outcome(row,a,path_,.5)))
        for r in detail:rows_out.append(dict(policy=name,**r))
        res={'pooled':section(rows,detail),'by_home':{}}
        for home in sorted(byhome):
            sub=[v for v in detail if v['home']==home]
            res['by_home'][home]=section(rows,sub)
        for k in ('loss_iou30_p20','ordinary_loss_iou30_p20','mean_reads','loss_iou50_p20','loss_iou30_p10','loss_iou30_p40'):
            res['macro_'+k]=float(np.mean([s[k] for s in res['by_home'].values()]))
        answer['policies'][name]=res
    output.write_text(json.dumps(answer,indent=2,sort_keys=True)+'\n')
    cases.write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in rows_out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('test','index','output','cases'):p.add_argument(k,type=Path)
    a=p.parse_args();score(a.test,a.index,a.output,a.cases)
