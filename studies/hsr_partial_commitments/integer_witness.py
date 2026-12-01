"""Can the separated one-bit ambiguity also be exhibited by native integer histograms?"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np

from physical_endpoints import NativeScorer,Physical,header,decision,rank
from ambiguity_wire import native,recover
from ambiguity import outcomes
from fields import scores

def candidates(start,target,n,high,rng):
    fixed=high.copy()
    chrom=fixed[:72].reshape(12,6).copy()
    # A high output chromatic bin depends on the two adjacent hue levels as well.
    fixed[:72]=(chrom|np.roll(chrom,1,axis=0)|np.roll(chrom,-1,axis=0)).ravel()
    free=~fixed;m=int(start[free].sum())
    if m==0:return []
    base=start[free]/m;tar=target[free]
    if tar.sum()==0:return []
    tar=tar/tar.sum()
    bank=[]
    for a in (.15,.30,.45,.60,.75,.85,.95,1.0):
        weights=(1-a)*base+a*tar;weights/=weights.sum()
        val=weights*m;floor=np.floor(val).astype('i8')
        needed=m-floor.sum();floor[np.argsort(-(val-floor),kind='stable')[:needed]]+=1
        for vector in [floor,*rng.multinomial(m,weights,size=16)]:
            out=start.copy();out[free]=vector;bank.append(out)
    return bank

def run(args):
    refs=json.loads(gzip.decompress(args.original.read_bytes()))['runs']
    conditional=json.loads(args.indiv.read_bytes())['conditional']
    eligible=[r for r in conditional if r['kind']=='1']
    assert len(eligible)==20
    found=[];best=None;sums=Counter(calls=20)
    with ZipFile(args.archive) as arc,TemporaryDirectory() as tmp:
        j=NativeScorer(arc,args.visual,tmp);phys=Physical(j)
        for row in eligible:
            room,old,date,name,call=[row[x] for x in ('room','old','date','name','call')]
            ep=refs[f'0.8|scope|{room}|{old}'];day=next(d for d in ep['dates'] if d['visit']==date)
            prior=day['rows'][name];paid=set();k=0
            for turn in day['rounds']:
                paid.update(turn['grants']);ref=j.query(room,old,date,name,tuple(prior['source']),tuple(sorted(paid)),'0.8')
                if ref is not None:k+=1
                if k==call:break
            pos,z,n,ctx,full=ref
            x,xy,sh,gp,gn,cut=ctx
            assert full==row['original_index']
            h=header(z,1);assert sha256(h).hexdigest()==row['header_sha256']
            counts=recover(z,n);assert counts is not None
            flags=np.rint(z).astype(bool)
            key_id='/'.join(map(str,(room,old,date,name,call)))
            rng=np.random.default_rng(int.from_bytes(sha256(key_id.encode()).digest()[:8],'big'))
            scope_hits=Counter();run_stats=Counter()
            for index,(p,local) in enumerate(pos):
                _,_,hist,_=j.plane(room,date,p)[local];m=len(j.plane(room,date,p)[local][0])
                other=recover(hist,m);assert other is not None
                bank=candidates(counts,other,n,flags,rng)
                if not bank:continue
                vectors=np.stack([native(b) for b in bank]);run_stats['evaluated']+=len(bank)
                signed=outcomes(scores(x@vectors.T,sh[:,None],gp[:,None],gn[:,None]),xy,cut)
                for loc in np.flatnonzero(signed!=full):
                    a=vectors[loc];y=int(signed[loc])
                    if header(a,1)!=h or decision(ctx,a)!=y:continue
                    run_stats['bit_identical_distinct_outcomes']+=1
                    if y not in scope_hits:
                        restored=recover(a,n);assert restored is not None and np.array_equal(restored,bank[loc])
                        cc,actual=phys.compare(room,date,name,pos,full,y)
                        assert y!=-1 and pos[y][0]==row['support'][0]
                        score=rank(cc,actual,True,row['first'],True)
                        record=dict(room=room,old=old,date=date,name=name,call=call,prior=row['prior'],
                           first=row['first'],possible_count=row['options_count'],certified_support=row['support'][0],
                           classifier_original=full,classifier_alternate=y,source_points=n,raw_hist_original=counts.tolist(),
                           raw_hist_alternate=restored.tolist(),header_sha256=row['header_sha256'],
                           alt_sha256=sha256(a.astype('<f8').tobytes()).hexdigest(),
                           physical=actual,classification=dict(cc))
                        found.append(record)
                        if best is None or score>best[0]:best=(score,record)
                    scope_hits[y]+=1
            cases=[r for r in found if (r['room'],r['old'],r['date'],r['name'],r['call'])==(room,old,date,name,call)]
            sums.update(run_stats)
            for key in ('pairs','two_shared_named','two_disjoint_named','two_one_unmatched','separated_over_10cm','separated_over_20cm','one_only_matches_requested'):
                sums[key]+=int(any(v['classification'].get(key,0) for v in cases))
    return sums,dict(alternatives=found,strongest=best[1] if best else None)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','visual','original','indiv','summary','private'):p.add_argument(k,type=Path)
    a=p.parse_args();summary,priv=run(a)
    a.summary.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    a.private.write_text(json.dumps(priv,indent=2,sort_keys=True)+'\n')
