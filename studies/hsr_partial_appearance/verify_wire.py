"""Independent replay of saved exact-header alternatives from the native ObChange ZIP."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import md5,sha256
import json
from pathlib import Path
import struct
import sys
import numpy as np
from zipfile import ZipFile

STUDIES=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(STUDIES/'hsr_visual_witness'))
from geometry import load_pcd,planes,proposals

SLICES=[slice(0,24),slice(24,48),slice(48,72),slice(72,77)]


def header(v,b):
    if not b:
        numbers=[]
        for sl in SLICES:
            g=v[sl].copy()
            numbers.extend([g.sum(),np.linalg.norm(g-g.mean())])
        return struct.pack('<8d',*numbers)
    m=2**b-1; codes=np.rint(v*m).astype(int)
    bits=''.join(format(int(c),'0%db'%b) for c in codes);bits=bits.ljust(((len(bits)+7)//8)*8,'0')
    return int(bits,2).to_bytes(len(bits)//8,'big')+struct.pack('<d',float(np.linalg.norm(v-codes/m)))


def integers(v,n):
    # Solve each S/V channel for its underlying twelve integer hue counts.
    w=v*v*n
    A=np.zeros((12,12))
    for i in range(12):
        A[i,i]=.68;A[i,(i-1)%12]=.16;A[i,(i+1)%12]=.16
    raw=np.r_[np.linalg.solve(A,w[:72].reshape(12,6)).ravel(),w[72:]]
    result=np.rint(raw).astype('i8')
    if min(result)<0 or result.sum()!=n or max(abs(raw-result))>1.e-6:return None
    return result


def native(v):
    f=v[:72].reshape(12,6);hue=.68*f+.16*(np.roll(f,1,axis=0)+np.roll(f,-1,axis=0))
    px=np.r_[hue.ravel(),v[72:]]
    return np.sqrt(px/px.sum())


def alternative(z,x,bit,n,recipe):
    kind,i,j=recipe
    if kind=='sort':
        labels=np.rint((2**bit-1)*z) if bit else np.repeat(np.arange(4),[24,24,24,5])
        alt=z.copy()
        for v in np.unique(labels):
            ix=np.flatnonzero(labels==v)
            indices=sorted(ix,key=lambda k:x[i,k])
            vals=sorted(z[ix],reverse=not j)
            alt[indices]=vals
        return alt
    counts=integers(z,n);assert counts is not None
    # Match the reference extractor's floating-point, count-valued histogram array.
    f=counts[:72].reshape(12,6).copy();gray=counts[72:].copy()
    if kind=='chrom':f[:,[i,j]]=f[:,[j,i]]
    elif kind=='gray':gray[[i,j]]=gray[[j,i]]
    elif kind=='hue':
        if i:f=f[::-1]
        f=np.roll(f,j,axis=0)
    else:raise AssertionError(kind)
    return native(np.r_[f.ravel(),gray])


def named_dist(x,sh,z,s):
    return .65*np.sqrt(np.maximum(0,1-np.clip(x@z,0,1)))+.35*np.minimum(abs(np.log((sh+.02)/(s+.02)))/np.log(3),1).mean(axis=1)


def costs(dot,shape,positive,negative):
    pos=np.minimum(.65*np.sqrt(np.maximum(0,1-np.clip(dot,0,1)))+.35*shape,positive)
    return pos+.30*np.maximum(0,.15+pos-negative)


def decision(context,z):
    x,xy,shape,positive,negative,threshold=context
    ds=costs(x@z,shape,positive,negative)
    j=int(np.argmin(ds));dist=np.sqrt(((xy-xy[j])**2).sum(axis=1))
    far=ds[dist>=.10];gap=far.min()-ds[j] if len(far) else .15
    return j if ds[j]+.20*max(0,.15-gap)<=threshold else -1


def certify(context,z,b):
    x,xy,shape,positive,negative,threshold=context
    # Derive all bounds from the transmitted bytes or the exactly decoded codes and radius.
    buf=header(z,b)
    if not b:
        moments=struct.unpack('<8d',buf);lo=np.zeros(len(x));hi=np.zeros(len(x))
        for i,sl in enumerate(SLICES):
            w=x[:,sl];mu=w.mean(axis=1); mass,sd=moments[2*i:2*i+2]
            span=sd*np.linalg.norm(w-mu[:,None],axis=1)
            lo+=np.maximum(0,np.maximum(mass*mu-span,mass*w.min(axis=1))-1e-9)
            hi+=np.minimum(1,np.minimum(mass*mu+span,mass*w.max(axis=1))+1e-9)
    else:
        bits=''.join(format(c,'08b') for c in buf[:-8])
        m=(1<<b)-1;q=np.array([int(bits[i:i+b],2) for i in range(0,77*b,b)])/m
        radi=struct.unpack('<d',buf[-8:])[0];norm=np.linalg.norm(q)
        lo=x@np.clip(q-.5/m,0,1);hi=x@np.clip(q+.5/m,0,1)
        if norm:
            a=np.clip((1+norm*norm-radi*radi)/(2*norm),-1,1); c=np.clip(x@q/norm,-1,1)
            delta=np.sqrt(np.maximum(0,(1-a*a)*(1-c*c)))
            lo=np.maximum(lo,a*c-delta);hi=np.minimum(hi,a*c+delta)
        lo=np.maximum(0,lo-1e-8);hi=np.minimum(hi,hi+1e-8)
    a=costs(hi,shape,positive,negative);d=costs(lo,shape,positive,negative);eps=1e-9
    if a.min()>threshold+eps:return -1
    j=int(np.argmin(d));others=np.delete(a,j)
    if len(others) and d[j]+eps>=others.min():return None
    distinct=np.linalg.norm(xy-xy[j],axis=1)>=.10
    lowconf,highconf=a[j],d[j]
    if distinct.any():
        lowconf=a[j]+.20*max(0,.15+a[j]-d[distinct].min())
        highconf=d[j]+.20*max(0,.15+d[j]-a[distinct].min())
    if highconf<threshold-eps:return j
    if lowconf>threshold+eps:return -1
    return None


def run(args):
    decode=lambda p:json.loads(p.read_bytes())
    with args.archive.open('rb') as f:
        check=md5()
        for chunk in iter(lambda:f.read(8<<20),b''):check.update(chunk)
    assert check.hexdigest()=='76b5f6e899fe30d2d7830507e6d05410'
    stored=args.witnesses.read_bytes();registered=decode(args.summary)
    assert sha256(stored).hexdigest()==registered['witness_sha256']
    arr=json.loads(gzip.decompress(stored))
    witness={(r['room'],r['anchor'],r['visit'],r['name'],r['call'],r['kind']):r for r in arr}
    assert len(witness)==len(arr)
    sealed=json.loads(gzip.decompress(args.prior.read_bytes()))['runs']
    cutoff=decode(args.visual/'results.json')['calibration_cutoffs']
    totals=defaultdict(Counter); source=ZipFile(args.archive); called=0; native_reads=set();history_counts=defaultdict(Counter)
    @lru_cache(None)
    def surface(room,date,p):
        cname=f'{room}/scene{date}/planes/{p}/merged_plane_clouds_ds002.pcd'
        xyz,rgb=load_pcd(source.read(cname)); table=planes(source.read(f'{room}/scene{date}/table.txt'))[p]
        proposals_here=proposals(xyz,rgb,table)
        native_reads.add(cname)
        return [(len(ix),ct,hist,sh) for ix,ct,hist,sh in proposals_here]
    for key,ep in sorted(sealed.items()):
        level,arm,room,old=key.split('|');old=int(old)
        if level!='0.8' or arm!='scope': continue
        cards={c['name']:c for c in decode(args.visual/'dispatch'/room/f'{old}_{old+1}.json')}
        gallery=[c for f in sorted((args.visual/'library').glob('*.json')) if f.stem!=room for c in decode(f)]
        sample_count=Counter();seen=defaultdict(list);tmpl_seen=set()
        for day in ep['dates']:
            date=day['visit'];seen_today=set();open_set=set()
            for turn in day['rounds']:
                open_set.update(turn['grants'])
                features=[(p,k,datum) for p in sorted(open_set) for k,datum in enumerate(surface(room,date,p))]
                if not features:continue
                xy=np.stack([d[1] for _,_,d in features]);x=np.stack([d[2] for _,_,d in features]);sh=np.stack([d[3] for _,_,d in features])
                gd=np.stack([named_dist(x,sh,np.array(c['h']),np.array(c['s'])) for c in gallery],axis=1)
                for name in sorted(day['rows']):
                    if name in seen_today:continue
                    recorded=day['rows'][name]
                    sd,sp,sk=recorded['source']
                    if sk<0:
                        c=cards[name];z=np.array(c['h']);shape=np.array(c['s']);n=c['n'];origin=('initial',room,old,name)
                    else:
                        n,_,z,shape=surface(room,sd,sp)[sk];origin=('written',room,sd,sp,sk)
                    active=(name,origin);first=active not in tmpl_seen;tmpl_seen.add(active)
                    selector=np.array([c['name']==name for c in gallery])
                    pos=gd[:,selector].min(axis=1) if selector.any() else np.full(len(x),np.inf)
                    neg=gd[:,~selector].min(axis=1) if (~selector).any() else np.full(len(x),np.inf)
                    shp=np.minimum(abs(np.log((sh+.02)/(shape+.02)))/np.log(3),1).mean(axis=1)
                    context=(x,xy,shp,pos,neg,cutoff[room]['fused'][level])
                    base=decision(context,z);sample_count[date,name]+=1;called+=1
                    native_z=integers(z,n);assert native_z is not None and native(native_z).tobytes()==z.tobytes()
                    if base>=0:
                        seen_today.add(name);target=recorded['pick'];p,k,_=features[base]
                        assert (p,k)==(target['plane'],target['local'])
                    for bit in (0,1,2,4,8):
                        kind=str(bit) if bit else 'blocks'
                        w=witness[room,old,date,name,sample_count[date,name],kind]
                        assert w['full']==base and w['first_use']==first and w['count']==n and w['source']==list(origin)
                        original_header=header(z,bit);assert sha256(original_header).hexdigest()==w['header_sha256']
                        unique=certify(context,z,bit)
                        assert w['certificate']==(unique is not None)
                        if unique is not None:assert unique==base
                        totals[kind].update(calls=1,certified=int(unique is not None))
                        for status,ref in w['witnesses'].items():
                            alt=alternative(z,x,bit,n,ref['recipe'])
                            assert sha256(alt.astype('<f8').tobytes()).hexdigest()==ref['alt_sha256']
                            assert np.min(alt)>=0 and abs(np.linalg.norm(alt)-1)<1e-12
                            assert header(alt,bit)==original_header
                            assert decision(context,alt)==ref['alternative']!=base
                            if status=='native':
                                v=integers(alt,n);assert v is not None and np.array_equal(native(v),alt)
                            totals[kind][status]+=1
                            if all(decision(past,alt)==oldout for past,oldout in seen[active]):
                                history_counts[kind][status]+=1
                                if origin[0]=='initial':history_counts[kind][status+'_original_card']+=1
                    seen[active].append((context,base))
            assert seen_today=={n for n,r in day['rows'].items() if r['pick'] is not None}
    for kind,vs in totals.items():
        target=registered['counts']['all'][kind];assert vs['wire']==target['exact_pair'] and vs['native']==target['integer_descriptor_pair']
        assert vs['certified']==target['certified'] and vs['calls']==target['calls']
    return dict(independent_cold_calls=called,declared_rows=len(arr),checked_distinct_source_pcds=len(native_reads),
                counts=totals,earlier_decisions_compatible_for_saved_examples=history_counts,
                witness_sha256=sha256(stored).hexdigest(),source_archive_md5=check.hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','visual','prior','summary','witnesses','out'):p.add_argument(k,type=Path)
    args=p.parse_args();out=run(args);args.out.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
