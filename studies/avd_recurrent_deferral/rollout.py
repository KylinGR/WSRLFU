"""Execute the published policy with an optional single SIGN deferral at a real camera view."""
import argparse
from collections import Counter,defaultdict
import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'avd_recurrent_history'))
from policy import World,RecurrentPolicy
from official_jobs import jobs as author_jobs
def save(p,v):p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def freeze(p,x):p.write_bytes(gzip.compress(json.dumps(x,separators=(',',':'),sort_keys=True).encode(),mtime=0))
def unpack(p):return json.loads(gzip.decompress(p.read_bytes()))
def logit(p):
    p=np.clip(p,.001,.999);return np.log(p/(1.-p))
def features(conf,gap,history):return [float(logit(conf)),float(gap),float(logit(max(history,default=0.)))]
def gate_choice(mode,conf,x,fit):
    if mode=='never':return False,None
    if mode=='once':return True,None
    if mode=='detector':return conf<fit['detector_cutoff'],float(conf)
    model=fit['logistic'];z=(np.array(x)-model['mean'])/model['scale']
    y=float(1/(1+np.exp(-np.clip(z@model['coefficients']+model['intercept'],-700,700))))
    if mode=='value':
        alt=fit['value_model'];z2=(np.asarray(x)-alt['mean'])/alt['scale']
        p2=float(1/(1+np.exp(-np.clip(z2@alt['coefficients']+alt['intercept'],-700,700))))
        return (p2-y)>fit['value_cutoff'],p2-y
    threshold=fit['primary_cutoff'] if mode=='learned' else float(mode.split('_')[1])
    return y<threshold,y

@torch.inference_mode()
def simulate(world,network,device,tickets,mode,fit=None):
    emb=network.encode(world);allow=world.features[-1];obj=tickets[0][2]
    conf=[]
    for name in world.names:
        p=world.rows[name].get('faster_rcnn_proposals')
        conf.append(float(p[3][obj-1]) if p else 0.)
    records=[]
    for low in range(0,len(tickets),128):
        bunch=tickets[low:low+128];cur=np.array([world.index[t[3]] for t in bunch]);n=len(cur);state=None
        paths=[[] for _ in bunch];first=[None]*n;active=np.ones(n,dtype=bool);past=[[] for _ in bunch]
        for step in range(1,126):
            q,state=network.step(emb[cur],allow[cur],state);scores=q.cpu().numpy();decisions=scores.argmax(1)
            for i in np.flatnonzero(active):
                idx=int(cur[i]);fr=world.names[idx];kind=int(decisions[i]);take=kind;finish=False
                if kind==0:
                    if first[i] is None:
                        legal=[a for a in range(1,7) if world.successors[idx,a]!=idx]
                        alternative=max(legal,key=lambda a:(scores[i,a],-a)) if legal else None
                        gap=float(scores[i,0]-scores[i,alternative]) if legal else 0.
                        previous=[v for v in past[i] if v!=idx][:2]
                        x=features(conf[idx],gap,[conf[v] for v in previous])
                        desired,pred=gate_choice(mode,conf[idx],x,fit)
                        can=alternative is not None and step<125
                        first[i]=dict(frame=fr,step=step,raw_confidence=conf[idx],predictors=x,eligible=can,
                                      learned_probability=pred,chosen_deferral=bool(desired and can))
                        if desired and can:take=alternative
                    if take==0:finish=True
                dest=-1 if take==0 else int(world.successors[idx,take]);paths[i].append([fr,kind,take,None if dest<0 else world.names[dest]])
                if finish or step==125:active[i]=False
                if dest>=0:cur[i]=dest
                past[i]=[idx]+[v for v in past[i] if v!=idx][:2]
            if not np.any(active):break
        for ticket,route,opp in zip(bunch,paths,first):
            records.append(dict(ticket=ticket,events=route,first=opp))
    return records

def all_runs(kind,data,repo,weights,work,device,fitfile):
    network=RecurrentPolicy(weights,device);groups=defaultdict(list)
    if kind=='train':
        for key,roster in json.loads((work/'train_jobs.json').read_bytes()).items():
            s,num=key.split('/');obj=int(num)
            for j,(fr,source) in enumerate(roster):groups[s,obj].append((source,j,obj,fr,s))
        permitted=('once',);fit=None
    else:
        for (s,obj),rr in author_jobs(repo).items():
            for suite,j,fr in rr:groups[s,obj].append((suite,j,obj,fr,s))
        fit=json.loads(fitfile.read_bytes());permitted=('never','once','detector','learned','value','fixed_0.50','fixed_0.80','fixed_0.95')
    assert len({s.rsplit('_',1)[0] for s,obj in groups})==(12 if kind=='train' else 2)
    out={}
    for (s,obj),roster in sorted(groups.items()):
        w=World(data,s,obj,device)
        actual=roster
        if kind=='test':
            # Replicate the exact sorted native starts/batch dimensions of the independently audited
            # reference. Dummy episodes are conditional on graph and initial predictions only.
            with torch.inference_mode():
                first,_=network.step(network.encode(w),w.features[-1])
            acts=first.argmax(1).cpu().numpy();arrivals=defaultdict(list);required={w.index[r[3]] for r in roster}
            for j,act in enumerate(acts):
                nxt=int(w.successors[j,act])
                if act and nxt!=j:arrivals[nxt,w.present[j]].append(j)
            for t in roster:
                j=w.index[t[3]];act=acts[j];nxt=int(w.successors[j,act])
                if act and nxt!=j:required.update(arrivals[nxt,w.present[j]]);required.add(nxt)
            byname={r[3]:r for r in roster}
            actual=[byname.get(w.names[j],('auxiliary',j,obj,w.names[j],s)) for j in sorted(required)]
        for mode in permitted:
            result=simulate(w,network,device,actual,mode,fit)
            real={r['ticket'][3]:r for r in result if r['ticket'][0]!='auxiliary'}
            # Official catalog rows may repeat a camera/identity across the two suites. Count the jobs
            # separately while preserving the route of their identical initial physical state.
            out.setdefault(mode,[]).extend(dict(real[t[3]],ticket=t) for t in roster)
        print(kind,s,obj,len(roster),flush=True)
    freeze(work/(kind+'_traces.json.gz'),out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=('train','test'))
    for k in ('data','repo','weights','work'):p.add_argument(k,type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--fit',type=Path)
    a=p.parse_args();all_runs(a.kind,a.data,a.repo,a.weights,a.work,a.device,a.fit)
