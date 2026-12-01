"""Certified continuous minimax regret for a persistent receiver with two attempts."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

HERE = Path(__file__).resolve().parent
import importlib.util
spec = importlib.util.spec_from_file_location('two_station_parent', HERE.parent/'two_station_disclosure'/'run.py')
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
FEES = (.05, .25, .5)
LAMBDAS = (0., .01)
RATES = (0., .1, .25, .4, .5, .6, .75, 1.)
METRICS = ('loss','reads','second_read','delay','correct','wrong','unverified','open','reported_surface','reported_through')
TOL = 1e-8


def write(name, obj):
    (HERE/name).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n')


def load(name):
    return json.loads((HERE/name).read_bytes())


def digest(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def design_key(fee, lam):
    return f'{fee:g}/{lam:g}'


def basis(p):
    return np.array((1., p, p*p))


def extrema(q, lo=0., hi=.5):
    """Max of each row polynomial at endpoints or its concave interior vertex."""
    a, b, c = np.moveaxis(q, -1, 0)
    v0 = (c*lo+b)*lo+a
    v1 = (c*hi+b)*hi+a
    states = np.where(v0 >= v1, lo, hi)
    vals = np.maximum(v0, v1)
    root = np.divide(-b, 2*c, out=np.zeros_like(b), where=c < -1e-14)
    value = (c*root+b)*root+a
    inside = (c < -1e-14) & (root > lo) & (root < hi) & (value > vals)
    return np.where(inside, value, vals), np.where(inside, root, states)


class Form:
    def __init__(self, rows, fee, lam):
        self.native = rows
        tree = parent.Tree(rows, ((0.,0.),(.5,.5),(1.,1.)), fee, lam)
        self.tree = tree
        self.actions = [(h, a) for h, opts in tree.nodes.items() for a in opts]
        self.idx = {v:i for i, v in enumerate(self.actions)}
        n = len(self.actions)
        raw = np.stack([tree.nodes[h][a][0] for h, a in self.actions])
        c = 2*(raw[:,2] - 2*raw[:,1] + raw[:,0])
        self.coeff = np.column_stack((raw[:,0], raw[:,2]-raw[:,0]-c, c))
        parents = {}
        for h, a in self.actions:
            for child in tree.nodes[h][a][1]:
                parents[child] = self.idx[h,a]
        flow, rhs = [], []
        for h, opts in tree.nodes.items():
            row = np.zeros(n)
            row[[self.idx[h,a] for a in opts]] = 1.
            if h != 'root':
                row[parents[h]] = -1.
            flow.append(row)
            rhs.append(float(h == 'root'))
        self.flow = csr_matrix(flow)
        self.rhs = np.array(rhs)
        self.single = np.array([not (h.startswith('root/E/') and a=='L') for h,a in self.actions])
        self.all = np.ones(n, bool)

    def enumerate(self):
        def expr(h):
            out = []
            for a, (_, kids) in self.tree.nodes[h].items():
                head = self.idx[h,a]
                for branch in product(*(expr(k) for k in kids)):
                    out.append((head,)+sum(branch, ()))
            return out
        raw = expr('root')
        P = np.zeros((len(raw), len(self.actions)), dtype=np.uint8)
        for i, row in enumerate(raw):
            P[i, list(row)] = 1
        return P

    def table(self, tab):
        x = np.zeros(len(self.actions))
        def take(h):
            a = tab[h]
            x[self.idx[h,a]] = 1.
            for child in self.tree.nodes[h][a][1]:
                take(child)
        take('root')
        return x

    def seal(self,x):
        assert max(abs(self.flow@x-self.rhs))<1e-7
        return {h+'|'+a:float(xi) for (h,a),xi in zip(self.actions,x) if xi>1e-12}

    def thaw(self,obj):
        x = np.array([obj.get(h+'|'+a,0.) for h,a in self.actions])
        assert max(abs(self.flow@x-self.rhs)) < 1e-7
        return x


class Opponents:
    def __init__(self, form, pure):
        raw = pure@form.coeff
        _, ids, counts = np.unique(raw.round(12), axis=0, return_index=True, return_counts=True)
        self.C = raw[ids]
        self.ids = ids
        self.count = counts
        self.all_coeff = raw

    def witness(self, coeff, lo=0., hi=.5):
        v, p = extrema(coeff-self.C, lo, hi)
        i = int(np.argmax(v))
        return float(v[i]), float(p[i]), int(self.ids[i])

    def oracle(self,p):
        value = self.all_coeff@basis(p)
        i = int(np.flatnonzero(value <= min(value)+1e-12)[0])
        return float(value[i]), i

    def census(self):
        C = self.C
        below = 0
        max_gap, reversal = 0., 0.
        max_record = None
        reverse_record = None
        for start in range(0,len(C),32):
            block = C[start:start+32,None,:] - C[None,:,:]
            vmax, pmax = extrema(block)
            ends = np.maximum(block[:,:,0], block@basis(.5))
            ij = vmax.argmax(axis=1)
            peak = vmax[np.arange(len(ij)),ij]
            gap = peak - ends.max(axis=1)
            below += int(sum(self.count[start:start+len(ij)][gap>1e-8]))
            i = int(np.argmax(gap)); j = int(ij[i])
            if gap[i]>max_gap:
                max_gap = float(gap[i])
                max_record = {'policy_id':int(self.ids[start+i]), 'opponent_id':int(self.ids[j]), 'p':float(pmax[i,j]),
                              'continuous_regret':float(peak[i]), 'endpoint_regret':float(ends[i].max())}
            eligible = np.where(ends < 1e-10, vmax, -np.inf)
            i, j = np.unravel_index(np.argmax(eligible), eligible.shape)
            if eligible[i,j] > reversal+1e-12:
                reversal = float(eligible[i,j])
                reverse_record = {'policy_id':int(self.ids[start+i]),'opponent_id':int(self.ids[j]),
                                  'p':float(pmax[i,j]),'end_differences':[float(block[i,j,0]),float(block[i,j]@basis(.5))],
                                  'interior_difference':reversal,'difference_coeff':block[i,j].tolist()}
        return {'pure_policies':len(self.all_coeff),'distinct_quadratics':len(C),'pure_with_understated_regret':below,
                'largest_regret_understatement':max_gap,'regret_witness':max_record,'largest_pair_reversal':reversal,
                'pair_witness':reverse_record}


def solve(form, opp, P, *, single=False, continuous=True):
    mask = form.single if single else form.all
    acts = len(mask)
    rates = [0., .5]
    eq = hstack((form.flow, csr_matrix((len(form.rhs),1))),format='csr')
    for iteration in range(80):
        B = np.stack([basis(p) for p in rates])
        refs = np.array([opp.oracle(p)[0] for p in rates])
        ub = np.column_stack((B@form.coeff.T,-np.ones(len(rates))))
        res = linprog(np.r_[np.zeros(acts),1.], A_ub=ub,b_ub=refs,A_eq=eq,b_eq=form.rhs,
                      bounds=[(0.,float(v)) for v in mask]+[(None,None)],method='highs',
                      options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        assert res.success,res.message
        x = res.x[:-1]; upper, worst, competitor = opp.witness(x@form.coeff)
        adversary = -res.ineqlin.marginals
        permitted = ~np.any(P[:,~mask], axis=1)
        lower = np.min(opp.all_coeff[permitted] @ (adversary@B))-adversary@refs
        assert abs(res.fun-lower) < 1e-8
        if not continuous or upper-lower <= TOL:
            return x, {'continuous_upper':upper,'finite_lower':float(lower),'gap':float(upper-lower),
                'worst_rate':worst,'worst_opponent_id':competitor,'exchange_points':rates,'iterations':iteration+1,
                'adversary':[[p,float(w)] for p,w in zip(rates,adversary) if w>1e-11]}
        assert min(abs(worst-p) for p in rates)>1e-10
        rates.append(worst)
    raise RuntimeError('exchange bound not closed')


def fit():
    _, rows = parent.read_rows(True)
    assert len(rows)==102
    persist, results = {}, {}
    P = None
    for fee, lam in product(FEES, LAMBDAS):
        k = design_key(fee,lam)
        f = Form(rows,fee,lam)
        if P is None:
            P = f.enumerate()
        opponent = Opponents(f,P)
        policies = {}; certs = {}
        for name, one, cont in [('continuous',False,True),('endpoints',False,False),('one_station',True,True)]:
            policies[name],certs[name]=solve(f,opponent,P,single=one,continuous=cont)
        for p in RATES:
            policies[f'informed_{p:g}']=P[opponent.oracle(p)[1]].astype(float)
        policies['midpoint']=policies['informed_0.25']
        for name in ('none','early','late','early_late','both'):
            policies[name]=f.table(parent.fixed(f.tree,name))
        census=opponent.census()
        witnesses={}
        for name in ('regret_witness','pair_witness'):
            record=census[name]
            if record:
                witnesses[name]={label:f.seal(P[record[label]]) for label in ('policy_id','opponent_id')}
        scores={}
        for name,x in policies.items():
            coeff=x@f.coeff
            val, p, j=opponent.witness(coeff)
            ends=max(float(coeff@basis(z))-opponent.oracle(z)[0] for z in (0.,.5))
            scores[name]={'worst':val,'worst_p':p,'worst_opponent':j,'endpoint_value':ends,
                          'endpoint_understatement':val-ends, 'coeff':coeff.tolist()}
        persist[k]={'policies':{name:f.seal(x) for name,x in policies.items()},'census_witnesses':witnesses}
        results[k]={'certificates':certs,'census':census,'fitted_scores':scores}
        print(k,certs['endpoints']['gap'],certs['continuous']['gap'],census['pure_with_understated_regret'],
              census['largest_pair_reversal'],flush=True)
    write('frozen.json',persist)
    write('fit.json',{'fitted_tickets':len(rows),'frozen_sha256':digest('frozen.json'),
                       'protocol_sha256':digest('PROTOCOL.md'),'all_conditions':results})


def ticket_outcomes(rows, form, x, fee, lam):
    # Execute a realization plan against each fixed sensor symbol pair. On an
    # externally specified history its terminal reach probability is x at that leaf.
    cache={}
    def leaves(obs):
        if obs not in cache:
            leaf=[]
            def walk(h,reads,late):
                for a,(_,kids) in form.tree.nodes[h].items():
                    probability=x[form.idx[h,a]]
                    if probability <= 1e-14:
                        continue
                    if kids:
                        walk(h+'/'+a+'/'+str(obs[int(a=='L')]),reads+1,late or a=='L')
                    else:
                        leaf.append((int(a),reads,int(late),probability))
            walk('root',0,False)
            assert abs(sum(item[-1] for item in leaf)-1.)<1e-8
            cache[obs]=leaf
        return cache[obs]
    output = np.zeros((4,len(METRICS)))
    for row in rows:
        e,l=[s['paid'][0] for s in row['menu']]
        reference = row['current'][0]; gap=row['separation_s']
        for j,(m,n) in enumerate(product((0,1),repeat=2)):
            obs=(2 if m else e,2 if n else l)
            for y,number,late,probability in leaves(obs):
                assert y==0 or y in obs
                signed=bool(y)
                correct=int(signed and y==reference)
                wrong=int(signed and reference!=0 and y!=reference)
                unverified=int(signed and reference==0)
                opened=int(not signed)
                loss=fee*number+lam*late*gap+2*wrong+unverified+opened
                metrics=(loss,number,int(number==2),late*gap,correct,wrong,unverified,opened,int(y>0),int(y<0))
                output[j]+=probability*np.array(metrics)
    return output/len(rows)


def weights(p):
    return np.array(((1-p)**2,p*(1-p),p*(1-p),p*p))


def test():
    fitdata=load('fit.json'); frozen=load('frozen.json')
    assert fitdata['frozen_sha256']==digest('frozen.json') and fitdata['protocol_sha256']==digest('PROTOCOL.md')
    cohort,rows=parent.read_rows(False)
    assert len(cohort)==1050 and len(rows)==479
    counts={r['visit']:0 for r in cohort}
    for row in rows: counts[row['visit']]+=1
    results={}; P=None; maxerr=0.
    for fee,lam in product(FEES,LAMBDAS):
        key=design_key(fee,lam)
        form=Form(rows,fee,lam)
        if P is None: P=form.enumerate()
        opponent=Opponents(form,P)
        controls={name:form.thaw(value) for name,value in frozen[key]['policies'].items()}
        ref=np.array([controls[f'informed_{p:g}']@form.coeff@basis(p) for p in RATES])
        metrics={}
        for name,x in controls.items():
            coeff=x@form.coeff
            raw=ticket_outcomes(rows,form,x,fee,lam)
            panel=np.stack([weights(p)@raw for p in RATES])
            maxerr=max(maxerr,float(np.max(np.abs(panel[:,0]-np.array([coeff@basis(p) for p in RATES])))))
            assert np.max(np.abs(panel[:,4:8].sum(axis=1)-1))<1e-8
            excess=panel[:,0]-ref
            metrics[name]={'metrics_by_rate':panel.tolist(),'panel_excess':excess.tolist(),
                           'max_in_range_panel_excess':float(max(excess[:5])),'max_out_of_range_panel_excess':float(max(excess[5:])),
                           'hindsight_in_range':opponent.witness(coeff,0.,.5)[:2],
                           'hindsight_out_of_range':opponent.witness(coeff,.5,1.)[:2]}
        results[key]={'policies':metrics,'common_training_informed_references':ref.tolist()}
        print(key,[(n,round(metrics[n]['max_in_range_panel_excess'],5)) for n in ('continuous','endpoints','midpoint','early_late')],flush=True)
    assert maxerr<1e-8,maxerr
    write('results.json',{'fit_sha256':digest('frozen.json'),'registered_rates':RATES,'ordered_metrics':METRICS,
                          'scheduled':len(cohort),'pairs':len(rows),'eligible_by_visit':counts,'conditions':results,
                          'direct_ticket_vs_quadratic_max_error':maxerr})


if __name__=='__main__':
    {'fit':fit,'test':test}[sys.argv[1]]()
