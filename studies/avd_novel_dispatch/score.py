"""Inspect source target boxes only after all named, anonymized and compressed routes have been sealed."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from run import GROUPS, OPEN, STOP, Gallery, overlap, read


def load_trace(file):
    return json.loads(gzip.decompress(file.read_bytes()))


def score(work, sealed, destination):
    jobs=read(work/'actor'/'test_jobs.json')
    sequence=[(group,ticket) for group in GROUPS for ticket in jobs[group]]
    truth=read(work/'score'/'evaluation.json')
    galleries=Gallery(work/'actor')
    ntraces=sorted(sealed.glob('*.gz'))
    assert len(ntraces)==40
    locks={f.name:sha256(f.read_bytes()).hexdigest() for f in ntraces}
    results={}
    for fitted in ('registered_previous','strict_home'):
        for threshold in ('f1','p80'):
            prefix=f'{fitted}-{threshold}-'
            common=load_trace(sealed/(prefix+'full-0.gz'))
            detector=load_trace(sealed/(prefix+'detector-0.gz'))
            for file in [f for f in ntraces if f.name.startswith(prefix)]:
                records=load_trace(file)
                assert len(records)==len(sequence)
                mode,bits=file.stem[len(prefix):].rsplit('-',1);bits=int(bits)
                tab=defaultdict(Counter)
                for i,((group,ticket),r) in enumerate(zip(sequence,records)):
                    scene,name,obj,first=ticket
                    path=r['events'];im,choice,box=path[-1]
                    assert path[0][0]==first and len(path)<=13 and choice in (OPEN,STOP) and (box is None)==(choice==OPEN)
                    def adjudicate(im,box):
                        if box is None:return 'open'
                        observed=truth[scene][im]
                        identities={int(x[4]) for x in observed if overlap(box,x[:4])>.3}
                        if obj in identities:return 'correct'
                        if identities:return 'other_name'
                        if any(int(x[4])==obj for x in observed):return 'unconfirmed_with_target'
                        return 'unconfirmed_without_target'
                    label=adjudicate(im,box)
                    present=any(any(int(z[4])==obj for z in truth[scene][e[0]]) for e in path)
                    hbytes=sum(galleries.price(k,bits,mode) for k in r['headers'])
                    fbytes=sum(galleries.price(k,bits,'full') for k in r['purchases'])
                    c=Counter(jobs=1,views=len(path),signed=box is not None,acquired_target_visible=present,
                           exact_templates=len(r['purchases']),coarse_templates=len(r['headers']),
                           fine_bytes=fbytes,header_bytes=hbytes,bytes=hbytes+fbytes,
                           ambiguous_fallback=r['ambiguous_fallback'],usable_observations=r['available'])
                    c[label]+=1
                    for tag,base in [('full',common[i]['events']),('detector',detector[i]['events'])]:
                        when,signed,bb=base[-1]
                        y=adjudicate(when,bb)
                        c[tag+'_identical_route_box']+=path==base
                        c[tag+'_first_action_differs']+=path[0]!=base[0]
                        c[tag+'_view_sequence_differs']+=[e[0] for e in path]!=[e[0] for e in base]
                        c[tag+'_report_differs']+=(choice==STOP or signed==STOP) and (im,box)!=(when,bb)
                        c[tag+'_actor_only_correct']+=label=='correct' and y!='correct'
                        c[tag+'_reference_only_correct']+=label!='correct' and y=='correct'
                    if mode=='reopen':assert c['full_identical_route_box']==1
                    split='novel' if group in GROUPS[:2] else 'familiar'
                    for cell in (split,group,split+'/'+scene,split+'/'+str(obj)):
                        tab[cell].update(c)
                results[file.stem]=dict(tab)
                print(file.stem,flush=True)
    data=dict(arms=results,schedules_sha256=locks,source=read(work/'source.json'),thresholds=read(work/'calibration'/'frozen.json'))
    destination.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('traces',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();score(a.work,a.traces,a.out)
