"""Replay the full specified reader on real, distinct historical templates."""
from pathlib import Path
import argparse,gzip,json,sys
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hsr_learned_patrol'))
from replay_learned import Context,PatrolReader,NativeBroker,population,Scorer
def run(a):
    cases=json.loads(a.screen.read_bytes());tr=json.loads(gzip.decompress(a.trace.read_bytes()))
    providers=NativeBroker(a.work,a.geometry);sc=Scorer(a.visual);readers={};evidence=defaultdict(set)
    for room,old,cards,routes,classic,cuts in population(a.visual,a.work):
        readers[room]=Context(a.prep,room,classic)
    for k,x in tr['runs'].items():
        room=k.split('/')[0]
        for day in x['episode']['dates']:
            planes=set()
            for purchase in day['rounds']:
                planes.update(purchase['grants'])
                if planes:
                    for name in day['rows']:
                        evidence[(room,day['visit'],name)].add(tuple(sorted(planes)))
    out=[];stats=Counter()
    for c in cases['examples']:
        room,v,name,p=[c[k] for k in ('room','date','name','plane')]
        avail=evidence[(room,v+1,name)]
        stats['distinct_archive_cells']+=1
        if not avail:continue
        stats['with_a_next_dated_target_query']+=1
        context=readers[room];first=providers.day(room,v);first.purchase({},[p]);old=first.cache[p]
        vectors=context.current(room,v,p,old);cuts=json.loads((a.prep/'cutoffs'/f'{room}.json').read_bytes())
        records=[]
        for idstr in sorted(c['templates']):
            i=int(idstr);xy=old['center'][i].tolist();src=dict(name=name,xy=xy,plane=p,h=old['hist'][i].tolist(),s=old['shape'][i].tolist())
            orig=dict(plane=p,local=i,xy=xy)
            records.append((i,src,vectors[i],sc.adjudicate(room,v,name,{'pick':orig,'answer':'current'})[0]))
        for planes in sorted(avail):
            day=providers.day(room,v+1);day.purchase({},planes)
            for lev in ('0.8','0.9'):
                outputs=[]
                for i,card,vec,prior_truth in records:
                    reader=PatrolReader(context,'full',0);card=reader.register(f'prior/{i}',card,vec)
                    result=reader.pick(day.cache,room,v+1,card,cuts[lev]);pick=result[0] if result else None
                    truth=sc.adjudicate(room,v+1,name,{'pick':pick,'answer':'current' if result else 'open'})[0]
                    outputs.append(dict(prior_id=i,prior_grade=prior_truth,full_pick=[pick['plane'],pick['local']] if result else None,next_grade=truth))
                fine={tuple(x['full_pick']) if x['full_pick'] else None for x in outputs}
                support={x[0] if x is not None else None for x in fine};priority={p if x is None else x for x in support}
                stats['settings']+=1;stats['fine_varies']+=len(fine)>1
                stats['fine_varies_same_positive_support']+=len(fine)>1 and len(support)==1 and None not in support
                stats['support_varies_same_priority']+=len(support)>1 and len(priority)==1
                out.append(dict(room=room,visit=v,name=name,prior_plane=p,purchased=planes,cutoff=lev,results=outputs))
    a.out.write_text(json.dumps(dict(counts=stats,same_history_comparisons=out),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','visual','geometry','prep','screen','trace','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
