"""Evaluate all 389 primary queries directly on the existing full-reader sealed patrol."""
import argparse
from collections import Counter,defaultdict
import gzip,json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from native_field_score import NativeScorer,cold_record


def run(archive,visual,trace,wit):
    old=json.loads(gzip.decompress(trace.read_bytes()))['runs']
    wrows=json.loads(gzip.decompress(wit.read_bytes()))
    bank={(r['room'],r['anchor'],r['visit'],r['name'],r['call'],r['kind']):r for r in wrows}
    counts=defaultdict(lambda:defaultdict(Counter));examples={};calls=0
    with ZipFile(archive) as z,TemporaryDirectory() as scratch:
        judge=NativeScorer(z,visual,scratch)
        for key,ep in sorted(old.items()):
            q,arm,room,d=key.split('|');d=int(d)
            if (q,arm)!=('0.8','scope'):continue
            for day in ep['dates']:
                seen=set();num=Counter();paid=set();dt=day['visit']
                for each in day['rounds']:
                    paid.update(each['grants'])
                    for name,r in sorted(day['rows'].items()):
                        if name in seen:continue
                        ref=judge.query(room,d,dt,name,tuple(r['source']),tuple(sorted(paid)),q)
                        if ref is None:continue
                        if ref[-1]>=0:seen.add(name)
                        num[name]+=1;calls+=1
                        k=(room,d,dt,name,num[name])
                        for coding in ('blocks','1','2','4','8'):
                            cold_record(ref,r['prior_plane'],bank[k+(coding,)],counts,examples,k,judge.named_surfaces(room,dt,name))
                assert seen=={n for n,r in day['rows'].items() if r['pick']}
    assert calls==389
    return counts,examples

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','visual','trace','wit','result','examples'):p.add_argument(k,type=Path)
    a=p.parse_args();counts,examples=run(a.archive,a.visual,a.trace,a.wit)
    a.result.write_text(json.dumps(counts,sort_keys=True,indent=2)+'\n')
    a.examples.write_text(json.dumps(examples,sort_keys=True,indent=2)+'\n')
