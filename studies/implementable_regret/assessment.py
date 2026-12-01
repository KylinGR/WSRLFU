"""Blind held-out path execution; δ enters only the evaluator's four joint outcome weights."""
from collections import Counter
from functools import lru_cache
from itertools import product
import hashlib,json
import numpy as np
from engine import ROOT,PREV,SHIFTS,CONDITIONS,Oracle,merge,load,SIZES,SERVICES,encode
from evaluate import index,objective,bootstrap
FIELDS=['loss','time','fees','reads','correct','wrong','omitted']

def reach(pol,data,service,i,wing,h):
    early,late=SERVICES[service];state=(None,0,0,-1,-1);events=[]
    while True:
        sig,r,s,l,u=state; a,sign=pol['actions'][encode(state)];events.append(a)
        if a=='side':
            assert sig is None;state=(data[i,wing,True,r,0,'pass']['side'],r,s,l,u)
        elif a.startswith('read'):
            j=int(a[-1]);assert (l,u)[j]<0 and (sig is None or late is not None);bits=[l,u];bits[j]=h[j]
            state=(sig,r+(early if sig is None else 0),s+(late if sig is not None else 0),*bits)
        else:return events,data[i,wing,sig is not None,r,s,a],sign

def summaries(pol,data,n,service,fee):
    allvals=np.zeros((len(SHIFTS),n,len(FIELDS)));dims=np.array(SHIFTS);root=Counter();routes=Counter();wins=0
    for i in range(n):
        for wing,h in product((0,1),product((0,1),repeat=2)):
            events,row,mask=reach(pol,data,service,i,wing,h);calls=sum(a.startswith('read') for a in events);routes['+'.join(events)]+=1;root[events[0]]+=1;src=row['source'];d={}
            for now in product((0,1),repeat=2):
                m=np.where(np.equal(h,now),1.-dims,dims).prod(axis=1)/16.;sumcost=np.zeros(len(FIELDS))
                for c in (0,1):
                    read=next((q for q in row['receipt'] if src>=0 and q['cargo']==c and q['open']==now[src]),{});status,pen=objective(read,mask,row['served'],c,90,180);bill=row['elapsed']+fee*calls+pen;sumcost+=[bill,row['elapsed'],fee*calls,calls,status=='correct',status=='wrong',status=='omitted'];wins+=1
                allvals[:,i,:]+=m[:,None]*sumcost
    assert np.max(abs(allvals[:,:,4:].sum(axis=2)-1))<1e-10
    # Only one selected current channel can affect the results, hence no interaction in any field/layout, even when integrating both flips explicitly.
    assert np.max(abs(allvals[0]+allvals[3]-allvals[1]-allvals[2]))<1e-8
    for j,(l,u) in enumerate(SHIFTS):assert np.max(abs(allvals[j]-(allvals[0]+2*l*(allvals[2]-allvals[0])+2*u*(allvals[1]-allvals[0]))))<1e-8
    return allvals

def assess():
    # Complete matrices required. Never interpret a failed/missing trajectory file as a missed signature.
    frozen=json.loads((ROOT/'frozen_policies.json').read_text());fits=load('fit');test=load('test');assert len(fits)==576 and len(test)==1152
    decks=[index(fits,SIZES['fit']),index(test,SIZES['test'])];out={};max_fit_err=0.;states=0
    for service,fee in CONDITIONS:
        z=frozen[f'{service}/{fee}'];lookup=z['policies'];keys=set(z['anchors'].values())|{z['pass_policy']}|{v['id'] for g in z['games'].values() for v in g['support']}
        train={k:summaries(lookup[k],decks[0],6,service,fee) for k in keys};observed={k:summaries(lookup[k],decks[1],12,service,fee) for k in keys};states+=len(keys)*18*2*4*4*2
        for k,v in train.items():
            c=lookup[k]['coef'];expected=c[0]+np.array(SHIFTS)@np.array(c[1:]);max_fit_err=max(max_fit_err,float(np.max(abs(v[:,:,0].mean(axis=1)-expected))))
        # This oracle sees intact test branches and true shift: a retrospective ceiling, never a deployable model.
        hindsight=Oracle(merge(test),service,fee);ret=[]
        for j,pos in enumerate(SHIFTS):
            pid=z['anchors'][str(tuple(float(v) for v in pos))];oracle=observed[pid][j];ref=hindsight.value(pos);assert ref<=oracle[:,0].mean()+1e-7
            methods={f'minimax_{q}':sum(v['p']*observed[v['id']][j] for v in g['support']) for q,g in z['games'].items()};methods.update(center=observed[z['anchors']['(0.25, 0.25)']][j],zero=observed[z['anchors']['(0.0, 0.0)']][j],always_pass=observed[z['pass_policy']][j],delta_aware_train=oracle)
            rec={}
            for name,v in methods.items():
                means=dict(zip(FIELDS,map(float,v.mean(axis=0))));layout=v[:,0]-oracle[:,0]; rec[name]=dict(means=means,loss_by_layout=v[:,0].tolist(),excess_vs_drift_aware_fit=float(layout.mean()),excess_vs_heldout_hindsight=means['loss']-ref,paired_layout_bootstrap_vs_drift_aware_fit=bootstrap(layout));
            ret.append(dict(shift=list(pos),heldout_hindsight_cost=ref,methods=rec))
        out[f'{service}/{fee}']=ret
    assert max_fit_err<1e-7
    (ROOT/'heldout.json').write_text(json.dumps(dict(layouts=12,trajectory_branches=1152,full_joint_outcomes_including_repeated_controller_applications=states,maximum_native_fit_vs_plane_error=max_fit_err,tests=out),indent=2,sort_keys=True)+'\n')
    print('complete',max_fit_err,'joint outcomes',states)
    for k,rr in out.items():print(k,[(m,round(max(r['methods'][m]['excess_vs_drift_aware_fit'] for r in rr),4)) for m in ['minimax_*','center','zero','always_pass']],flush=True)
if __name__=='__main__':assess()
