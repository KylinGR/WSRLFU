"""Audit new physical outcomes, hashes, model-access records, and independent motor traces."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
def main():
    assert (HERE/'fresh_completed.json').exists()
    known=json.loads((HERE/'fresh_registry.json').read_bytes())['seeds']
    counts={k:Counter() for k in ('deferred','full')};match=Counter();hist={k:Counter() for k in counts};sum_time=Counter()
    budgets={k:Counter() for k in counts}
    branches={k:Counter() for k in counts};both=Counter()
    rawfiles=[]
    for i,g,c in product(range(24),range(2),range(2)):
        pair={};base=HERE/'fresh_raw'/f'{i:03}_{g}_{c}'
        for name,count in counts.items():
            d=base/name;e=json.loads((d/'episode.json').read_bytes());assert e['config']['seed']==known[i]
            rawfiles.append((str((d/'episode.json').relative_to(HERE)),hashlib.sha256((d/'episode.json').read_bytes()).hexdigest()))
            cap={k['kind']:k for k in e['receipts']};end=cap.get('cargo')
            for stage,r in cap.items():
                if r['turned']:
                    rgb=np.array(Image.open(d/(stage+'.png')).convert('RGB'))
                    assert hashlib.sha256(rgb.tobytes()).hexdigest()==r['raw_sha']
                    count['rgb_sources_verified']+=1
            calls={x['stage']:x for x in e['online_model_calls']}
            front=calls['front'];side=calls.get('side');terminal=calls.get('terminal')
            recent=sum((x.get('new_model_cells',[]) for x in e['online_model_calls']),[])
            assert len(set(map(tuple,recent)))==len(recent)
            answer=e['declared'];valid=bool(e['completed'] and e['core']==0 and
                cap['initial']['turned'] and cap['initial']['source_pixels'][2]>=20 and abs(cap['initial']['rail']-1.68)<.1 and end and
                end['turned'] and end['source_pixels'][c]>=20 and abs(end['rail'])<.1 and terminal and
                terminal['returned']==answer==c and terminal['photo']==end['raw_sha'])
            count['worlds']+=1;count['complete']+=e['completed'];count['valid_receipt']+=valid
            count['wrong_or_unsupported']+=bool(answer>=0 and not valid)
            count['unfilled']+=answer<0;count['failed_physics']+=not e['completed']
            count['category_'+str(c)+'_valid']+=valid
            count['early_named_identity']+=sum('returned' in k or 'photo' in k for k in calls.values() if k['stage']!='terminal')
            count['cells_at_front']+=len(front['new_model_cells']);count['total_cells_cold']+=len(recent)
            count['had_no_rare_model_read']+=all(x[1]!=0 for x in recent)
            hist[name][str(front['new_model_cells'])]+=1
            if side:
                sk=str(side['symbol']);budgets[name][sk+':calls']+=1;budgets[name][sk+':new_rows']+=len(side['new_model_cells'])
            sum_time[name]+=e['time']-e['decision']
            branches[name][str((e['first'],e['continuation']))]+=1
            pair[name]=(e,cap,calls,valid)
        l,lc,lcalls,lv=pair['deferred'];r,rc,rcalls,rv=pair['full']
        match['worlds']+=1
        match['root']+=l['first']==r['first'];match['continuation']+=l['continuation']==r['continuation']
        match['same_actual_time']+=abs(l['time']-r['time'])<1.e-9 and abs(l['decision']-r['decision'])<1.e-9
        match['same_signed_outcome']+=lv==rv and l['declared']==r['declared']
        match['all_acquired_images_same']+=set(lc)==set(rc) and all((lc[k]['turned'],lc[k]['raw_sha'])==(rc[k]['turned'],rc[k]['raw_sha']) for k in lc)
        with np.load(base/'deferred/motion.npz') as a,np.load(base/'full/motion.npz') as b:
            match['same_integrated_motion']+=all(np.array_equal(a[key],b[key]) for key in ['trace','carriage'])
    report={'layouts':24,'height_counts':[8,8,8],'conditions':counts,'paired':match,
            'mean_elapsed':{k:s/96 for k,s in sum_time.items()},'lookup_pattern_at_front':hist,
            'lookups_by_side':budgets,'physical_routes':branches,
            'ordered_episode_json_aggregate':hashlib.sha256(json.dumps(rawfiles,separators=(',',':')).encode()).hexdigest()}
    (HERE/'fresh_results.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':main()
