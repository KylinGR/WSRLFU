"""Post-hoc temporal eligibility under public stamps and conservative within-scene pairing."""
from collections import Counter
from pathlib import Path
import json
from certificate import TRAIN, model, features, distance
from weak_optimality import solve, RULES
from weak_audit import attainable, universal

BASE=Path(__file__).resolve().parent
MODES=("full","shared","separate_identity")
COHORTS=("all","published_after_all","published_before_all")

def calculate():
    sources=json.loads((BASE/"source_audit.json").read_text())
    rows=json.loads((BASE/"measurements.json").read_text())
    registered=json.loads((BASE/"weak_optimality.json").read_text())["totals"]
    ids,meta,observed,refs=model(rows)
    cells={i:None if val and not ref else int(bool(val) and val==ref) for i,(val,ref) in enumerate(zip(observed,refs))}
    witnessed={i:int(bool(val) and val==ref) for i,(val,ref) in enumerate(zip(observed,refs))}
    visits=sorted({r["visit"] for r in rows if r["visit"] not in TRAIN})
    configurations={}
    names=("original_fixed_bank","published_past_only","within_scene_past_only")
    for name in names:
        per={};combined={k:Counter() for k in COHORTS}
        for v in visits:
            scene,idx=v.split('-')
            earlier={k for k in TRAIN if sources[k]['end_pose_stamp']<sources[v]['start_pose_stamp']}
            banks=TRAIN if name=="original_fixed_bank" else (earlier if name=="published_past_only" else {k for k in earlier if k.split('-')[0]==scene and int(k.split('-')[1])<int(idx)})
            pool=[i for i,identifier in enumerate(ids) if identifier[0] in banks]
            group="published_after_all" if earlier==TRAIN else "published_before_all"
            scores=Counter()
            for r in rows:
                if r["visit"]!=v:continue
                scores["registered_queries"]+=1
                if not r["menu"]:continue
                scores["legal_tickets"]+=1
                if len(pool)<16:
                    scores["insufficient_training"]+=1
                    continue
                menu=r["menu"];pref=int(menu[1]["range"]<menu[0]["range"])
                support=[]
                for a in menu:
                    f=features(a);support.append(set(sorted(pool,key=lambda i:(distance(f,meta[i]),ids[i]))[:16]))
                E,L=support;scores['modeled_tickets']+=1
                sums=(sum(witnessed[k] for k in E),sum(witnessed[k] for k in L))
                chosen=pref if sums[0]==sums[1] else int(sums[0]<sums[1])
                for label,j in [('reference_model',chosen),('nearest_baseline',pref)]:
                    read=menu[j]['paid'][0];truth=r['current'][0]
                    state='withheld' if not read else 'unverified' if not truth else 'correct' if read==truth else 'contradicted'
                    scores[label+'_'+state]+=1
                scores['reference_vs_nearest_disagreements']+=int(chosen!=pref)
                for m in MODES:
                    scoresets=attainable(E,L,cells,m)
                    direct=universal(scoresets,pref)
                    certified={}
                    for rule,truth in zip(RULES,direct):
                        ok,n,robust_set=solve(E,L,cells,pref,m,rule)
                        assert bool(truth)==ok and truth==robust_set
                        scores[m+'_'+rule+'_certified']+=ok
                        scores[m+'_'+rule+'_reads']+=n
                        certified[rule]=ok
                    if m=='full':
                        scores['endpoint_only']+=int(certified['weak'] and not certified['tie_broken'])
                        scores['no_common_optimum']+=int(not certified['weak'])
            per[v]=dict(group=group,available_calibrations=sorted(banks),available_training_records=len(pool),counts=dict(sorted(scores.items())))
            combined['all'].update(scores);combined[group].update(scores)
        configurations[name]=dict(visits=per,cohorts={k:dict(sorted(v.items())) for k,v in combined.items()})
    orig=configurations['original_fixed_bank']['cohorts']['all']
    for m in MODES:
        for r in RULES:
            for metric in ('reads','certified'):
                k=m+'_'+r+'_'+metric;assert orig[k]==registered[k]
    return dict(design='Post-hoc timing sensitivity; authors report random timestamp biases; cross-scene published clock order is only a replay assumption',calendar_authenticity='unverified',cutoff='maximum of the three published calibration end stamps',configurations=configurations)

if __name__=="__main__":
    output=calculate();(BASE/'clock_sensitivity.json').write_text(json.dumps(output,sort_keys=True,indent=2)+'\n')
    print(json.dumps({name:{k:[s.get(x,0) for x in ('legal_tickets','modeled_tickets','insufficient_training','full_weak_certified','separate_identity_weak_certified','full_tie_broken_certified','separate_identity_tie_broken_certified','endpoint_only','no_common_optimum','reference_model_correct','nearest_baseline_correct')] for k,s in val['cohorts'].items()} for name,val in output['configurations'].items()}))
