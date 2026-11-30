"""One inference per actually requested frame, with no observation cache or gold stream."""
import argparse,gzip,json
from pathlib import Path
from geometry import TRAIN,H
from planner import Planner,ORDERS,POLICIES
from trial import run

def main():
    from sensor import Sensor,get
    from freeze import check
    p=argparse.ArgumentParser();p.add_argument('tar',type=Path);p.add_argument('--device',default='cuda:0')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    a=p.parse_args();check()
    reg=json.loads((H/'geometry.json').read_bytes()); net=Sensor(a.device);model=Planner(json.loads((H/'fit.json').read_bytes()))
    jobs=[j for j in reg['jobs'] if j['home'] not in TRAIN][a.shard::a.shards]
    target=H/f'live_{a.shard}.jsonl.gz';part=target.with_suffix('.part')
    with a.tar.open('rb') as f,gzip.open(part,'wt',encoding='utf8') as file:
        for j in jobs:
            native={k:x['im'] for k,x in j['views'].items()}
            # The actor receives only the known path length and its paid-read callback.
            # It has no handle on other branches, mask addresses, home or recording ID.
            def read(k):return net.read(get(f,native[k]))
            for policy in POLICIES:
                for q in ORDERS:
                    row=run(model,q,policy,j['path_m'],read)
                    row.update(id=j['id'],home=j['home'],sequence=j['sequence'])
                    file.write(json.dumps(row,separators=(',',':'))+'\n')
    part.replace(target)
if __name__=='__main__':main()
