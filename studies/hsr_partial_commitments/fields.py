"""The decision fields exposed by a compressed, permanently stored old appearance."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

PARTIAL=Path(__file__).resolve().parents[1]/'hsr_partial_appearance'
sys.path.insert(0,str(PARTIAL))
from ambiguity_wire import wire
from partial import scores,block_dot_bounds
from quantized import unpack
from run import choose,minimum,matrix

OPEN=-1
EPS=1.e-9

@dataclass(frozen=True)
class Context:
    hist: np.ndarray
    xy: np.ndarray
    shape: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    positions: tuple
    far: np.ndarray


def context(cache,room,date,name,shape,classic):
    positions=[]; features=[];gallery=[]
    for p,data in sorted(cache.items()):
        if not len(data['hist']):continue
        positions.extend((p,j) for j in range(len(data['hist'])))
        features.append(data)
        key=(room,date,p)
        if key not in classic.by_cloud:
            classic.by_cloud[key]=matrix(data,classic.gallery)[2]
        gallery.append(classic.by_cloud[key])
    if not features:return None
    xy=np.concatenate([d['center'] for d in features])
    hist=np.concatenate([d['hist'] for d in features])
    dims=np.concatenate([d['shape'] for d in features])
    shape_distance=np.minimum(abs(np.log((dims+.02)/(np.asarray(shape)+.02)))/np.log(3),1).mean(axis=1)
    gm=np.concatenate(gallery);which=classic.names==name
    far=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)>=.10
    return Context(hist,xy,shape_distance,minimum(gm,which),minimum(gm,~which),tuple(positions),far)


def wire_bounds(h,x,bits):
    if not bits:
        lo,hi=block_dot_bounds(x,np.frombuffer(h,dtype='<f8').reshape(4,2))
        return lo.sum(axis=0),hi.sum(axis=0)
    levels=(1<<bits)-1
    coarse=unpack(h[:-8],bits)/levels
    radius=float(np.frombuffer(h[-8:],dtype='<f8')[0])
    lo=x@np.maximum(0,coarse-.5/levels)
    hi=x@np.minimum(1,coarse+.5/levels)
    n=float(np.linalg.norm(coarse))
    if n>0:
        c=np.clip((1+n*n-radius*radius)/(2*n),-1,1)
        v=np.clip(x@coarse/n,-1,1)
        spread=np.sqrt(np.maximum(0,1-c*c)*np.maximum(0,1-v*v))
        lo=np.maximum(lo,c*v-spread);hi=np.minimum(hi,c*v+spread)
    return np.maximum(0,lo-1e-8),np.minimum(1,hi+1e-8)


def project(options,positions,prior):
    support={OPEN if j==OPEN else positions[j][0] for j in options}
    route={prior if j==OPEN else positions[j][0] for j in options}
    return tuple(sorted(support)),tuple(sorted(route))


def outer_set(low,high,far,cut):
    """Overapproximate full-reader outputs, jointly testing possible winners and margins."""
    winner_ceiling=float(np.min(high))
    winners=np.flatnonzero(low<=winner_ceiling+EPS)
    choices=[]
    can_open=False
    for j in winners:
        # Conditioning on j winning bounds its score by every other upper score.
        # Its runner-up margin among sufficiently distant candidates is nonnegative.
        max_winning_score=min(high[j],winner_ceiling)
        if far[j].any():
            best_margin=high[far[j]].min()-low[j]
            worst_margin=max(0.,low[far[j]].min()-max_winning_score)
            optimistic=low[j]+.20*max(0.,.15-best_margin)
            pessimistic=max_winning_score+.20*max(0.,.15-worst_margin)
        else:
            optimistic,pessimistic=low[j],max_winning_score
        if optimistic<=cut+EPS:choices.append(int(j))
        if pessimistic>=cut-EPS:can_open=True
    if can_open:choices.insert(0,OPEN)
    assert choices
    return choices


def answer_from_dot(ctx,dot,cut):
    v=scores(dot,ctx.shape,ctx.positive,ctx.negative)
    j,_,confidence=choose(v,ctx.xy)
    return j if confidence<=cut else OPEN


def outcomes(ctx,cut,coding,header,mode):
    if ctx is None or cut is None:return [OPEN]
    if coding=='full':
        return [answer_from_dot(ctx,ctx.hist@np.frombuffer(header,dtype='<f8'),cut)]
    bits=int(coding)
    if mode=='ordinary' and bits:
        q=unpack(header,bits)/((1<<bits)-1)
        return [answer_from_dot(ctx,ctx.hist@q,cut)]
    low,high=wire_bounds(header,ctx.hist,bits)
    if mode=='ordinary':
        return [answer_from_dot(ctx,(low+high)*.5,cut)]
    lo=scores(high,ctx.shape,ctx.positive,ctx.negative)
    hi=scores(low,ctx.shape,ctx.positive,ctx.negative)
    return outer_set(lo,hi,ctx.far,cut)


def make_card(raw,source,coding,mode):
    z=np.array(raw['h'],dtype=float)
    if coding=='full':payload=z.astype('<f8').tobytes()
    else:
        bits=int(coding);payload=wire(z,bits)
        if mode=='ordinary' and bits:payload=payload[:-8]
    return dict(name=raw['name'],shape=raw['s'],source=source,header=payload)
