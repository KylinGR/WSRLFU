"""Independent root-regret certification for two adaptive physical preview arms."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations,product
import json,hashlib,sys
import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent;MAIN=HERE.parent/'door_probe_patrol'
MOTORS=('pass','wait','descend');VIEWS=('side','probe');TOL=2.e-8

def dump(p,j):
    p.write_text(json.dumps(j,indent=2,sort_keys=True)+'\n')
def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rload(p):
    return json.loads(p.read_bytes())
def cut(poly, delta):
    """Clip a convex polygon by delta[0]+delta[1:] dot x <= 0."""
    if len(poly)==0:return []
    nxt=[];a=poly[-1];va=delta[0]+delta[1:]@a
    for b in poly:
        vb=delta[0]+delta[1:]@b
        ina=va<=1e-10;inb=vb<=1e-10
        if ina!=inb:
            ratio=va/(va-vb);nxt.append(a+ratio*(b-a))
        if inb:nxt.append(b)
        a=b;va=vb
    return nxt

def partition(forms):
    # Global nondominated, potentially optimal planes. Remove duplicate planes
    # and all policies which lose everywhere in the complete source-cost box.
    a=np.unique(np.round(np.asarray(forms),11),axis=0)
    box=np.array([[0.,0.],[90.,0.],[90.,90.],[0.,90.]])
    values=a[:,:1]+a[:,1:]@box.T
    keep=[]
    for j,x in enumerate(a):
        dom=np.all(values<=values[j]+1e-9,axis=1)&np.any(values<values[j]-1e-8,axis=1)
        if not np.any(dom): keep.append(x)
    a=np.asarray(keep)
    retained=[]
    for j,x in enumerate(a):
        poly=list(box)
        for r in a:
            poly=cut(poly,x-r)
            if not poly:break
        if poly:retained.append((x,poly))
    assert retained
    return retained

def merged(parts):
    return np.array([r for r,poly in parts])

def corners(low,high):
    return np.array([[low[0],low[1]],[high[0],low[1]],[high[0],high[1]],[low[0],high[1]]])

class Node:
    def __init__(self):
        self.parts={};self.links={}
    def values(self,x):
        return {a:float(np.min(z[:,:1]+z[:,1:]@np.asarray(x)[:,None])) for a,ps in self.parts.items() for z in [merged(ps)]}
    def regret(self,lo,hi):
        """A convex (affine-minus-concave) loss on each optimal-policy cell."""
        output={}
        box_constraints=[np.array([lo[0],-1.,0.]),np.array([-hi[0],1.,0.]),
                         np.array([lo[1],0.,-1.]),np.array([-hi[1],0.,1.])]
        for a,parts in self.parts.items():
            vertices=[]
            for vec,poly in parts:
                p=poly
                for constraint in box_constraints:p=cut(p,constraint)
                vertices.extend(p)
            if not vertices: vertices=list(corners(lo,hi)) # numerical degeneracy, verified by normal-form LP
            points=np.asarray(vertices)
            costs=np.stack([(f[:,:1]+f[:,1:]@points.T).min(axis=0) for b,bs in self.parts.items() for f in [merged(bs)]])
            ind=list(self.parts).index(a)
            output[a]=float(np.max(costs[ind]-costs.min(axis=0)))
        return output

def integrity(bank):
    ids={(a['pass']['i'],a['pass']['g'],a['pass']['late'],a['pass']['c']):a for a in bank}
    mismatch=Counter();sc=Counter()
    for (i,g,l,c),a in ids.items():
        if c:continue
        b=ids[i,g,l,1]
        for path,r in a.items():
            for k in ('front','side','probe','time','ok','source'):
                mismatch[k]+=int(r[k]!=b[path][k])
            for v in (r,b[path]):
                sc['eligible']+=int(v['ok'] and v['source'])
                sc['false_native_read']+=int(v['obs']>=0 and not(v['ok'] and v['source'] and v['obs']==v['c']))
                sc['missed_eligible_read']+=int(v['ok'] and v['source'] and v['obs']!=v['c'])
    return {'paired_mismatch':dict(mismatch),'decoder':dict(sc)}

def cue(tree,checks,a):
    return tree['_'.join((*checks,a,'pass'))][a]

def compile_model(train,prior):
    nodes={};q={};ess=[]
    weights=np.array([(prior if t['pass']['c'] else 1-prior) for t in train])
    def build(history,checks,idx):
        node=Node();nodes[history]=node
        for act in MOTORS:
            tag='_'.join((*checks,act));values=[train[i][tag] for i in idx];mass=weights[idx];mass=mass/mass.sum()
            f=np.zeros(2);ok=np.array([x['ok'] and x['source'] for x in values])
            f[int(act=='wait')]=mass@ok
            v=mass@np.array([x['time']+90*int(not k) for x,k in zip(values,ok)])
            node.parts[act]=partition([[v,*f]])
        for act in VIEWS:
            if act in checks:continue
            groups=defaultdict(list)
            for i in idx:groups[cue(train[i],checks,act)].append(i)
            counts=[weights[grp].sum()/weights[idx].sum() for grp in groups.values()]
            child_forms=[];node.links[act]={}
            for obs,grp in groups.items():
                key=(*history,act,obs);node.links[act][obs]=key
                child_forms.append(build(key,(*checks,act),grp))
            fs=[]
            for selection in product(*child_forms):
                fs.append(sum(p*vec for p,vec in zip(counts,selection)))
            node.parts[act]=partition(fs)
        return merged(partition([x for ps in node.parts.values() for x,_ in ps]))
    fronts=defaultdict(list)
    for i,t in enumerate(train):fronts[t['pass']['front']].append(i)
    for f,ix in fronts.items():build((f,),(),ix)
    return nodes

def normal_form_regret(node,lo,hi):
    by={a:merged(ps) for a,ps in node.parts.items()};out={}
    for a,ps in by.items():
        worst=0.
        for b,rs in by.items():
            if a==b:continue
            for r in rs:
                diff=ps-r
                z=linprog([0,0,-1],A_ub=np.c_[-diff[:,1:],np.ones(len(diff))],b_ub=diff[:,0],
                          bounds=list(zip(lo,hi))+[(None,None)],method='highs')
                assert z.success
                worst=max(worst,-z.fun)
        out[a]=worst
    return out

def bounds(mask,p,cells):
    w=(1-p,p)
    lo=np.zeros(2);hi=np.zeros(2)
    for s in (0,1):
        for c in (0,1):
            if mask[2*s+c]:
                lo[s]+=w[c]*cells[s,c]
                hi[s]+=w[c]*cells[s,c]
            else:
                hi[s]+=w[c]*90.
    return lo,hi

def reg_action(node,lo,hi):
    risk=node.regret(lo,hi);a=min(risk,key=risk.get)
    return a,risk[a]

def policy_for(node,seen,p,cells):
    """Query only historical model entries; true cargo never enters this routine."""
    w=[1-p,p];seen=list(seen);opened=[]
    while True:
        lo,hi=bounds(seen,p,cells);a,risk=reg_action(node,lo,hi)
        if risk<TOL:return a,opened,tuple(seen)
        candidates=[]
        for s in (0,1):
            available=[c for c in range(2) if not seen[s*2+c]]
            if not available:continue
            c=max(available,key=lambda j:w[j]);haz=[]
            for virtual in (0.,45.,90.):
                low=lo.copy();high=hi.copy();low[s]+=w[c]*virtual;high[s]-=w[c]*(90.-virtual)
                haz.append(reg_action(node,low,high)[1])
            candidates.append((float(np.round(np.mean(haz),10)),float(np.round(max(haz),10)),s,c))
        assert candidates
        _,_,s,c=min(candidates)
        # Only the chosen source/class row becomes visible on the next pass.
        # The hidden failure rate of this dispatch is not an input.
        seen[2*s+c]=1;opened.append([s,c])

def get_policy(nodes,p,cells):
    rules={}
    def build(history,seen):
        a,new,mask=policy_for(nodes[history],seen,p,cells)
        rules['/'.join(map(str,history))]={'action':a,'new':new,'mask':mask}
        if a in VIEWS:
            for child in nodes[history].links[a].values():build(child,mask)
    for h in nodes:
        if len(h)==1:build(h,[0]*4)
    return rules

def stage_fit():
    train=rload(MAIN/'fit_table.json');legal=integrity(train)
    assert max(legal['paired_mismatch'].values())==legal['decoder']['false_native_read']==legal['decoder']['missed_eligible_read']==0
    den=np.zeros((2,2));err=np.zeros((2,2))
    for world in train:
        for tag,row in world.items():
            if row['ok'] and row['source']:
                s=int(tag.split('_')[-1]=='wait');c=row['c'];den[s,c]+=1;err[s,c]+=row['obs']!=c
    assert np.all(den>0)
    cells=90*err/den
    gold=rload(MAIN/'plans.json');report={'support_audit':legal,'fit_worlds':len(train),'calibration_rows_per_cell':den.tolist(),'full_model_for_reference':cells.tolist(),'priors':{}}
    for p in (.5,.875):
        nodes=compile_model(train,p);ref=gold[f'mixed/{p}/signed/adaptive'];summary={}
        for h,node in nodes.items():
            k='/'.join(map(str,h));q=node.values(cells@np.array([1-p,p]))
            y=ref['q'][k]
            assert q.keys()==y.keys() and max(abs(q[a]-y[a]) for a in q)<1.e-7,(k,q,y)
            if len(h)!=1:continue
            ordinary=[];robust=[];error=0.
            for m in product((0,1),repeat=4):
                lo,hi=bounds(m,p,cells);risks=node.regret(lo,hi);ind=normal_form_regret(node,lo,hi)
                error=max(error,max(abs(risks[a]-ind[a]) for a in risks))
                lq=node.values(lo);hq=node.values(hi)
                goal=ref['action'][k]
                if risks[goal]<TOL:robust.append(m)
                if all(lq[b]>=hq[goal]-TOL for b in lq if b!=goal):ordinary.append(m)
            assert error<1e-7
            summary[k]={'true_model_q':q,'native_calibration_action':ref['action'][k],
                        'robust_support':[list(v) for v in robust],'ordinary_support':[list(v) for v in ordinary],
                        'minimum_robust':min(map(sum,robust)),'minimum_ordinary':min(map(sum,ordinary)),
                        'policy_planes_by_root':{a:len(ps) for a,ps in node.parts.items()},'independent_lp_error':error}
        rules=get_policy(nodes,p,cells)
        report['priors'][str(p)]={'front_support':summary,'policy':rules,
                                  'all_fitted_qs_match':True,'checked_histories':len(nodes)}
    dump(HERE/'fit.json',report)
    dump(HERE/'fit_lock.json',{'files':{k:filehash(HERE/k) for k in ('DESIGN.md','audit.py','fit.json')},
                               'source':{k:filehash(MAIN/k) for k in ('fit_table.json','plans.json')}})

def stage_test():
    assert (MAIN/'results.json').exists()
    lock=rload(HERE/'fit_lock.json');assert all(filehash(HERE/n)==z for n,z in lock['files'].items())
    assert all(filehash(MAIN/n)==z for n,z in lock['source'].items())
    test=rload(MAIN/'test_table.json');fit=rload(HERE/'fit.json');original=rload(MAIN/'results.json')
    out={'worlds':len(test),'heldout_model_diagnostics':integrity(test),'priors':{}}
    for p in (.5,.875):
        rules=fit['priors'][str(p)]['policy'];cnt=Counter();modelhist=Counter();dist=Counter()
        for tree in test:
            h=[tree['pass']['front']];path=[];reads=[]
            while True:
                key='/'.join(map(str,h))
                if key not in rules:
                    a='pass';cnt['unfitted_history']+=1;break
                a=rules[key]['action'];reads+=rules[key]['new']
                if a not in VIEWS:break
                value=cue(tree,tuple(path),a);path.append(a);h.extend((a,value))
            tag='_'.join((*path,a));row=tree[tag];modelhist[len(reads)]+=1
            assert len(reads)==len(set(map(tuple,reads)))
            cnt['supported']+=int(row['ok'] and row['source'] and row['obs']==row['c'])
            cnt['motion_failure']+=int(not row['ok']);cnt['unfilled_physical_success']+=int(row['ok'] and row['obs']<0)
            cnt['both']+=int(len(path)==2);cnt['jobs']+=1;dist[tag]+=1
        ref=original['estimates'][f'mixed/trained_mixed/{p}/signed']['adaptive']
        assert dict(dist)==ref['routes'] and cnt['supported']==ref['counts'].get('supported',0)
        out['priors'][str(p)]={'counts':dict(cnt),'route_matches':True,'routes':dict(dist),'disclosed_rows_per_cold_job':dict(modelhist),'source_result':ref['counts']}
    dump(HERE/'test.json',out)

if __name__=='__main__':
    if sys.argv[1]=='fit':stage_fit()
    elif sys.argv[1]=='test':stage_test()
    else:raise ValueError('use fit or test')
