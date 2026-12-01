import argparse,gzip,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from reader import Context,PatrolReader
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'hsr_partial_appearance'))
from run import NativeBroker,population,instance,public_decision,compare
from score import Scorer

def start(reader,cards,old,root,room):
    with np.load(root/'old'/room/f'{old}.npz') as src:
        items=dict(zip(src['names'],src['emb']))
    return [reader.register(f"old/{room}/{old}/{c['name']}",c,items[c['name']]) for c in cards]

def collect(a):
    provider=NativeBroker(a.work,a.geometry);runs={};variants=[]
    for room,old,cards,routes,classic,_ in population(a.visual,a.work):
        ctx=Context(a.prep,room,classic)
        cuts=json.loads((a.prep/'cutoffs'/f'{room}.json').read_bytes())
        for q in ('0.8','0.9'):
            settings=[('full',0,arm) for arm in ('scope','fresh','one')]+[(mode,b,'scope') for b in (4,8) for mode in ('reopen','permanent','naive')]
            for mode,b,arm in settings:
                actor=PatrolReader(ctx,mode,b)
                ep=instance(room,old,start(actor,cards,old,a.prep,room),routes,provider.day,actor,cuts[q],arm)
                k=f'{room}/{old}/{q}/{mode}/{b}/{arm}'
                if mode=='reopen':
                    assert public_decision(runs[f'{room}/{old}/{q}/full/0/scope']['episode'])==public_decision(ep)
                runs[k]=dict(episode=ep,costs=actor.costs())
        key=f'{room}/{old}/0.8/full/0/scope'
        for day in runs[key]['episode']['dates'][:2]:
            for n,r in day['rows'].items():
                if not r['wrote']:continue
                actor=PatrolReader(ctx,'full',0);skip=(n,day['lag'])
                ep=instance(room,old,start(actor,cards,old,a.prep,room),routes,provider.day,actor,cuts['0.8'],'scope',skip=skip)
                variants.append(dict(baseline=key,skip=skip,episode=ep))
        print(room,old,len(runs),len(variants),flush=True)
    a.trace.write_bytes(gzip.compress(json.dumps(dict(runs=runs,variants=variants),sort_keys=True,separators=(',',':')).encode(),mtime=0))

def score(a):
    raw=json.loads(gzip.decompress(a.trace.read_bytes()));runs=raw['runs'];scorer=Scorer(a.visual);data=defaultdict(Counter);by_window={}
    for k,rec in runs.items():
        room,old,q,mode,b,arm=k.split('/');ep=rec['episode'];full=runs[f'{room}/{old}/{q}/full/0/scope']['episode']
        c=Counter(rec['costs'])
        c.update(compare(public_decision(full),public_decision(ep)))
        for day in ep['dates'][1:]:
            c['surfaces']+=len(day['opened']);c['pcd_bytes']+=day['pcd_bytes']
            for n,r in day['rows'].items():
                c[scorer.adjudicate(room,day['visit'],n,r)[0]]+=1
        by_window[k]=c;data[f'{q}/{mode}/{b}/{arm}'].update(c)
    suppress=Counter()
    for variant in raw['variants']:
        n,lag=variant['skip'];base=runs[variant['baseline']]['episode'];ep=variant['episode']
        x,y=public_decision(base)[lag],public_decision(ep)[lag]
        a1=x['rows'][n];a2=y['rows'][n]
        suppress['writes']+=1
        suppress['first_different']+=a1['asked'][:1]!=a2['asked'][:1]
        suppress['surfaces_different']+=x['opened']!=y['opened']
        suppress['next_report_different']+=a1['pick']!=a2['pick']
    a.out.write_text(json.dumps(dict(arms=data,by_window=by_window,withhold_one=suppress),sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    cli=argparse.ArgumentParser();sub=cli.add_subparsers(required=True)
    p=sub.add_parser('collect');p.set_defaults(fn=collect)
    for key in ('work','visual','geometry','prep','trace'):p.add_argument(key,type=Path)
    p=sub.add_parser('score');p.set_defaults(fn=score)
    for key in ('visual','trace','out'):p.add_argument(key,type=Path)
    a=cli.parse_args();a.fn(a)
