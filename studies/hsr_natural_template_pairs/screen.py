"""Enumerate all distinct historical proposals actually signed at a fixed date and surface."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse,gzip,json

def groups(a):
    paths=json.loads(gzip.decompress(a.base.read_bytes()))
    receipts=defaultdict(lambda:defaultdict(set));sources={}
    def observe(r,tag,room):
        for day in r['dates']:
            for name,v in day['rows'].items():
                if v['pick'] is not None:
                    p=v['pick'];key=(room,day['visit'],name,p['plane'])
                    receipts[key][p['local']].add(tag)
    for tag,r in paths['runs'].items():observe(r['episode'],tag,tag.split('/')[0])
    for i,r in enumerate(paths['variants']):observe(r['episode'],'withheld/'+str(i),r['baseline'].split('/')[0])
    ext=json.loads(gzip.decompress(a.gates.read_bytes()))['gates']
    for key,modes in ext.items():
        for mode,ep in modes.items():observe(ep,mode+'/'+key,key.split('/')[0])
    out=[]
    for (room,date,name,plane),ids in sorted(receipts.items()):
        if len(ids)>1:
            out.append(dict(room=room,date=date,name=name,plane=plane,templates={str(k):sorted(tags) for k,tags in ids.items()}))
    return dict(distinct_dated_named_supports=len(receipts),multiple_templates=len(out),rooms=dict(Counter(x['room'] for x in out)),examples=out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','gates','out'):p.add_argument(k,type=Path)
    a=p.parse_args();s=groups(a);a.out.write_text(json.dumps(s,sort_keys=True,indent=2)+'\n');print({k:v for k,v in s.items() if k!='examples'})
