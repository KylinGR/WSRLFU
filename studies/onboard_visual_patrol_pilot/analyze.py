import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from fitted import HERE,Reader,grade_source,ERROR,UNKNOWN
TASKS=('selective','always','no_return','carry','bayes','truth_bayes')
def status(row,read):
    if not row['service']:return 'motor_failure'
    a=row['declared']
    if a<0:return 'unknown'
    g=int(abs(row['rail_final'])<.1)
    if min(abs(row['rail_final']),abs(row['rail_final']-1.68))>.1:return 'world_not_settled'
    if a!=g:return 'wrong'
    support=any(read(r['feat'])==a and grade_source(r,a) for r in row['reads'] if r['kind'] in ('balcony','dock_return'))
    return 'supported' if support else 'true_unsupported'
def load():
    rows={}
    for p in (HERE/'test_raw').glob('*/*/*/mission.json'):
        r=json.loads(p.read_text());c=r['config'];rows[(c['i'],c['world'],r['policy'])]=r
    return rows
def main():
    data=load()
    if len(data)!=48*4*len(TASKS):raise AssertionError(('incomplete',len(data)))
    read=Reader(json.loads((HERE/'fit.json').read_text())['threshold']);out={};cluster={}
    for name in TASKS:
        rows=[data[(i,w,name)] for i in range(48) for w in range(4)]
        totals=Counter();strata=defaultdict(Counter);bytruth=defaultdict(Counter);values=[]
        for r in rows:
            z=status(r,read);ret=int(r['returned']);loss=r['elapsed']+(0 if z=='supported' else UNKNOWN if z=='unknown' else ERROR)
            totals.update([z]);totals['returned']+=ret;totals['service_completed']+=int(r['service']);totals['images']+=len(r['reads'])
            st=r['config']['stratum'];strata[st].update([z]);strata[st]['returned']+=ret;strata[st]['cases']+=1
            bytruth[r['config']['new']].update([z])
            values.append([r['elapsed'],int(z in ('wrong','true_unsupported','world_not_settled')),ret,loss,int(z=='supported')])
        a=np.asarray(values).reshape(48,4,5).mean(axis=1)
        cluster[name]=a;out[name]=dict(counts=dict(totals),strata={k:dict(v) for k,v in strata.items()},truth={str(k):dict(v) for k,v in bytruth.items()},
                                     mean_seconds=float(a[:,0].mean()),mean_loss=float(a[:,3].mean()),supported_fraction=float(a[:,4].mean()))
    rand=np.random.default_rng(1491988).integers(0,48,size=(20000,48))
    def effect(d):
        return [float(d.mean()),*np.quantile(d[rand].mean(1),[.025,.975]).tolist()]
    z=cluster['selective'];b=cluster['always']
    ci=dict(time_saved_vs_always=effect(b[:,0]-z[:,0]),increase_unlicensed_vs_always=effect(z[:,1]-b[:,1]),
            loss_vs_bayes=effect(z[:,3]-cluster['bayes'][:,3]))
    blind=Counter()
    for i in range(48):
        for old in (0,1):
            a,c=(data[(i,2*old+j,'selective')] for j in (0,1))
            if a['config']['stratum']!='blocked':continue
            blind['matched_hidden_state_pairs']+=1
            by=lambda r:{q['kind']:q for q in r['reads']}
            u,v=by(a),by(c)
            same=all(k in u and k in v and u[k]['sha']==v[k]['sha'] for k in ('historical','balcony'))
            blind['identical_early_and_balcony_pixels']+=int(same)
            blind['both_returned']+=int(a['returned'] and c['returned'])
            blind['both_supported_distinct_current']+=int(status(a,read)=='supported' and status(c,read)=='supported' and a['declared']!=c['declared'])
            blind['distinct_near_camera_hash']+=int('dock_return' in u and 'dock_return' in v and u['dock_return']['sha']!=v['dock_return']['sha'])
    f=out['selective']['strata'];delta=f['blocked']['returned']/f['blocked']['cases']-f['open']['returned']/f['open']['cases']
    answer={'jobs_per_method':192,'paired_layouts':48,'integrations':len(data),'policy':out,'paired_effects_estimate_low_high':ci,'matched_intervention':dict(blind),
            'blocked_open_return_rate_difference':delta,'prospective_primary_passed':z[:,4].mean()>=.85 and ci['time_saved_vs_always'][1]>5 and ci['increase_unlicensed_vs_always'][2]<=.05}
    (HERE/'results.json').write_text(json.dumps(answer,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
