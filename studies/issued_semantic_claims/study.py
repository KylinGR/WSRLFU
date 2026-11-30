from collections import Counter,defaultdict
from pathlib import Path
from registry import HERE,PREV,guard,sha,write
from certificate import bound
import json,sys
sys.path.insert(0,str(PREV))
from evaluate_routes import buy,status,columns
N=483; M=242; ETA=.05/(2*18)
CLASSES=('chair','sofa','toilet')
def rows(part):
    return [json.loads(line) for line in (HERE/(part+'_values.jsonl')).read_text().splitlines()]
def summary(part):
    guard(part); data=rows(part)
    poses=[json.loads(line) for line in (HERE/(part+'_poses.jsonl')).read_text().splitlines()]
    assert len(data)==len(poses)==(N if part=='calibration' else M)
    counts=defaultdict(Counter); visits=[];read_count=0;skipped=0
    for r,refs in zip(data,poses):
        tags=[]
        skipped+=int(any(r['missing']))
        for j,c in enumerate(CLASSES):
            sign,grades,gold,overlap=columns(r,'context',j)
            for q in ('exists','first'):
                base=f'{c}/{q}'
                reads,reply=buy(sign,grades,q,950,'adaptive');read_count+=reads
                if reply[0] is None:
                    tags.append(None);continue
                direct='yes_or_named' if (reply[0]==1 if q=='exists' else reply[0]!=3) else 'complete_negative'
                by_pose={p:status(reply,q,sign,tuple(frame[j] for frame in ref['gold']),[frame[j] for frame in ref['overlap']]) for p,ref in refs.items()}
                nominal=by_pose['nominal']; robust=all(v=='supported' for v in by_pose.values())
                assert nominal==status(reply,q,sign,gold,overlap)
                group=f'{base}/{direct}'
                for k in (base,group):
                    count=counts[k];count['issued']+=1;count['unsupported']+=int(not robust);count['nominal_unsupported']+=int(nominal!='supported')
                    for p,z in by_pose.items():count['unsupported_'+p]+=int(z!='supported')
                tags.append([base,group,nominal,robust])
        visits.append(tags)
    keys=[f'{c}/{q}'+end for c in CLASSES for q in ('exists','first') for end in ('','/yes_or_named','/complete_negative')]
    return {k:dict(counts[k],issued=counts[k]['issued'],unsupported=counts[k]['unsupported']) for k in keys},visits,dict(missing_visits=skipped,reads=read_count)
def authorize():
    c,_,audit=summary('calibration')
    bounds={k:bound(v['issued'],v['unsupported'],N,M,ETA) for k,v in c.items()}
    allow={k:b['min_issued']>0 and b['max_error_fraction']<=.10 for k,b in bounds.items()}
    packet=dict(source_statistics=c,bounds=bounds,authorize=allow,alpha=.05,eta=ETA,groups=len(c),audit=audit)
    write(HERE/'authorization.json',packet)
    (HERE/'authorization.sha256').write_text(sha(HERE/'authorization.json')+'\n')
def evaluate():
    c,visits,audit=summary('test');a=json.loads((HERE/'authorization.json').read_bytes());out={}
    for role in ('all_admissible','pooled','directional'):
        count=Counter();badvis=0
        for row in visits:
            bad=False
            for item in row:
                if item is None or (role!='all_admissible' and not a['authorize'][item[0 if role=='pooled' else 1]]):
                    count['withheld']+=1;continue
                count['issued']+=1
                count['nominal_supported']+=int(item[2]=='supported');count['robust_supported']+=int(item[3]);bad|=not item[3]
                if item[1].endswith('yes_or_named'):count['affirmative_or_named']+=1
            badvis+=int(bad)
        assert count['issued']+count['withheld']==6*M;out[role]=dict(count,visits_with_unsupported=badvis)
    groups={}
    for k,v in c.items():
        n=v['issued'];risk=v['unsupported']/n if n else None
        groups[k]=dict(v,empirical_error=risk,authorized=a['authorize'][k],within_reported_bound=risk is None or risk<=a['bounds'][k]['max_error_fraction'])
    result=dict(calibration=N,test=M,test_audit=audit,groups=groups,policies=out,
        qualified_directional=[k for k,v in a['authorize'].items() if v and k.count('/')==2],
        retained_one_direction=[k for k in c if k.count('/')==1 and a['authorize'][k+'/complete_negative']!=a['authorize'][k+'/yes_or_named']])
    write(HERE/'results.json',result)
if __name__=='__main__':
    {'authorize':authorize,'evaluate':evaluate}[sys.argv[1]]()
