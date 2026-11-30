"""One native two-floor camera tree and separate composed multi-preview fixtures."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from planner import Arc, TOL

STUDIES=Path(__file__).resolve().parents[1]
PATHS=('pass','wait','descend','s_pass','s_wait','s_descend')

def read(file):
    return json.loads(file.read_text())

def weights(k,kind):
    if kind=='uniform' or k==2 and kind=='equal':
        return np.full(k,1/k)
    return np.r_[.5,np.full(k-1,.5/(k-1))]

def source_id(p):
    return 1 if p in ('wait','s_wait') else 0

def native():
    rows=read(STUDIES/'rgb_alias_option/fit_records.json')
    index={(r['i'],r['g'],r['c'],r['path']):r for r in rows}
    assert len(index)==18*4*6
    # Fit source availability across types only after checking paired
    # pre-terminal signal / opportunity invariance on all calibration cases.
    for i in range(18):
        for g in range(2):
            for p in PATHS:
                a,b=[index[i,g,c,p] for c in range(2)]
                assert (a['side'],a['front'],a['source'],a['time'])==(b['side'],b['front'],b['source'],b['time'])
    prices=np.zeros((2,2))
    for s in range(2):
        for c in range(2):
            rr=[r for r in rows if source_id(r['path'])==s and r['c']==c and r['source']]
            assert rr
            prices[s,c]=90*np.mean([not(r['ok'] and r['obs']==r['c']) for r in rr])
    def arc(p,group):
        assert group
        eligible=np.mean([r['source'] and r['ok'] for r in group]);f=np.zeros(2)
        f[source_id(p)]=eligible
        return Arc(p,np.mean([r['time'] for r in group])+90*(1-eligible),tuple(f))
    graph=[]
    for symbol in (0,1):
        graph.append([arc(p,[r for r in rows if r['side']==symbol and r['path']==p]) for p in PATHS[3:]])
    root=[arc(p,[r for r in rows if r['path']==p]) for p in PATHS[:3]]
    sample=[r for r in rows if r['path']=='s_pass']
    root.append(Arc('side',0.,(0.,0.),tuple((sum(r['side']==s for r in sample)/len(sample),s) for s in (0,1))))
    graph.append(root)
    return graph,prices,rows

def topology(depth, omit, queue, data):
    """A designed chain of preview opportunities, not a continuous native trajectory."""
    rows=[r for r in data if r['c']==0]
    def mean(p,f):
        return float(np.mean([r[f] for r in rows if r['path']==p]))
    pass_t=mean('pass','time');low_t=mean('descend','time')
    upper_t=mean('s_wait','time')
    side_t=mean('s_pass','time')-pass_t
    # Known finite opportunity model. Two latent binary bits control two
    # different reachable-source characteristics, independent of cargo.
    grid=np.array([[0,0],[0,1],[1,0],[1,1]])
    signals=np.array([[.87 if w[0] else .13 for w in grid],
                      [.85 if w[1] else .15 for w in grid],
                      [.9 if w[0]==w[1] else .1 for w in grid]])
    graph=[]
    def build(belief,step):
        arcs=[Arc('omit',pass_t,(0.,0.,0.))]
        # A reported field must be supported; failing to acquire the source or
        # failing its decoder costs the same omission penalty.
        arcs[0]=Arc('omit',pass_t+omit,(0.,0.,0.))
        eligibility=[np.ones(4),.10+.88*grid[:,0],.12+.83*grid[:,1]]
        travel=[low_t,upper_t-2,upper_t-5]
        for s,name in enumerate(['lower','upper-A','upper-B']):
            q=float(belief@eligibility[s])
            extra=(12. if queue and step>=1 and s==0 else 0.)
            # In the announced queue scenario the lower return incurs the
            # added cost only after a preview. No stationary delay substitution.
            use=np.zeros(3);use[s]=q
            arcs.append(Arc(name,travel[s]+extra+omit*(1-q),tuple(use)))
        if step<depth:
            pr=float(belief@signals[step]);after=[]
            for mass,lik in [(1-pr,1-signals[step]),(pr,signals[step])]:
                child=build(belief*lik/mass,step+1)
                after.append((mass,child))
            arcs.append(Arc('preview-'+str(step+1),side_t*(.45 if step==0 else .35),(0.,0.,0.),tuple(after)))
        graph.append(arcs)
        return len(graph)-1
    build(np.array([.25]*4),0)
    return graph

def source_models(k,omit,kind):
    # Catalog ranks are anonymized by an independent fixed permutation.
    # No solver can use a semantic name or an actual dispatch identity.
    model=np.zeros((3,k))
    if kind=='coupled':
        rng=np.random.default_rng(875111+k)
        for s in range(3):
            model[s]=omit*rng.choice([0.,.05,.32,.82],size=k,p=[.46,.20,.19,.15])
        model[0]=model[0]*.42
    return model

def group_identities(likelihoods):
    """Sufficient exact gate: within a group the full upstream law matches."""
    tags=defaultdict(list)
    for c,view in enumerate(np.asarray(likelihoods)):
        tags[np.ascontiguousarray(view).tobytes()].append(c)
    return list(tags.values())

def cargo_cue_control():
    # Two routes produce a signed source for opposite subsets. The cue
    # law, and not the opaque entity names, determines the needed partition.
    p=np.array([.5,.5]);noisy=np.array([[.95,.05],[.05,.95]])
    independent=np.vstack([noisy.mean(axis=0)]*2)
    cost=np.array([[0.,90.],[90.,0.]])+20
    def exact(law):
        outcomes=[]
        for y in range(law.shape[1]):
            mass=p*law[:,y];costs=mass@cost
            outcomes.append((int(np.argmin(costs)),float(costs.min())))
        blind=float((p@cost).min());view=5+sum(v for a,v in outcomes)
        return {'root':'preview' if view<blind else 'direct','blind':blind,'preview':view,
                'continuations':[a for a,v in outcomes],'partition':group_identities(law)}
    return {'guarded':exact(noisy),'incorrectly_pooled':exact(independent)}
