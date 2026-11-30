"""Request actual RGB/annotation rows on demand. Audit both frames only after policies terminate."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
from masks import ALIASES,parse,receipt
from policy import CONTRACTS,answer,dispatch
from vision import RGB,probs,loadraw,ROOT
METHODS=('early','late','fit_prior','fit_old_rgb','fit_both_rgb','copy_old','rgb_only','full')
def run(tar,index):
    index=json.loads(index.read_text());fit=json.loads((ROOT/'fit.json').read_text())
    geometry=json.loads((ROOT/'registration.json').read_text());older=json.loads((ROOT.parent/'revisit_opportunity'/'registration.json').read_text())
    panels={'2to3':[m for r in geometry for m in r['matches']],'1to3':older['1to3']['matches']}
    cache={};score_cache={};image_cache={};digests={}
    engine=RGB()
    with tar.open('rb') as f:
        def get(key,i,kind):
            ofs=index[key]['packets'][i]['offsets'][kind];raw=loadraw(f,ofs)
            digests[f'{key}/{i}/{kind}']=hashlib.sha256(raw).hexdigest()
            return raw
        def service(source,target):
            key,i=source
            if source not in cache:cache[source]=parse(get(key,i,'labels'))
            if (source,target) not in score_cache:score_cache[source,target]=receipt(cache[source],target)
            return score_cache[source,target]
        def camera(source,target):
            key,i=source
            if source not in image_cache:image_cache[source]=engine.feature([get(key,i,'intensity')])[0]
            return probs(fit,target,image_cache[source])
        records={}
        for panel,rows in panels.items():
            jobs=[]
            for pair_id,row in enumerate(rows):
                sources=[(row['old_record'],row['old_i']),(row['new_record'],row['new_i'])]
                for name in ALIASES:
                    prior=probs(fit,name);events={}
                    for contract,req in CONTRACTS.items():
                        for cost in (1,2):
                            for method in METHODS:
                                asked=[];rgb=[]
                                def lookup(j):
                                    assert j not in asked;asked.append(j);return service(sources[j],name)['state']
                                def preview(j):
                                    assert j not in rgb;rgb.append(j);return camera(sources[j],name)
                                out=dispatch(method,req,cost,prior,lookup,preview)
                                events[f'{contract}/{cost}/{method}']=[out,asked,rgb]
                    jobs.append(dict(pair=pair_id,room=row['room'],sources=[list(s) for s in sources],target=name,events=events))
            records[panel]=jobs
        # An audit has a separate interface and is not available to the preceding decision code.
        for panel,jobs in records.items():
            for j in jobs:
                j['reference']=[service(tuple(s),j['target']) for s in j['sources']]
    out=dict(fit_sha256=hashlib.sha256((ROOT/'fit.json').read_bytes()).hexdigest(),digests=digests,panels=records)
    import gzip
    payload=json.dumps(out,separators=(',',':'),sort_keys=True).encode()
    with (ROOT/'decisions.json.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as z:z.write(payload)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tar',type=Path);p.add_argument('index',type=Path);a=p.parse_args();run(a.tar,a.index)
