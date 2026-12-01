"""Independent extensive-form LP/MILP for paid, partially observed mobile inspection."""
from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import math
import sys

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
CORNERS = tuple(product((0.0, .5), repeat=2))
POINTS = CORNERS + ((.25, .25), (.1, .4), (.4, .1), (.15, .15))
SERVICES = {'late12': (0, 12), 'free-clock': (0, 0), 'dock-only': (4, None)}
CONDITIONS = (('late12', 0), ('late12', 8), ('free-clock', 8), ('dock-only', 8))
MOTORS = ('pass', 'wait', 'descend')
METRICS = ('loss', 'time', 'reads', 'correct', 'wrong', 'omitted')
INDEX = {k:i for i,k in enumerate(METRICS)}


def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2)+'\n')


class Branches:
    def __init__(self, split):
        self.branches = {}
        base = STUDIES / 'priced_archive_patrol' / 'native' / split
        for fn in sorted(base.glob('*/*.json')):
            r = json.loads(fn.read_bytes())
            key = r['layout'], r['wing'], r['side_path'], r['root_delay'], r['side_delay'], r['route']
            assert key not in self.branches
            self.branches[key] = r
        self.layouts = sorted({k[0] for k in self.branches})
        assert len(self.branches) == {'fit':576, 'test':1152}[split]
        self.worlds = [(i,g,h) for i in self.layouts for g in (0,1) for h in product((0,1),repeat=2)]


class SequenceGame:
    # Each realization variable is the probability of following the corresponding
    # action prefix, conditional on the environment having supplied that prefix's signals.
    def __init__(self, data, service, fee):
        self.data = data
        self.service = service
        self.fee = fee
        self.columns = []
        self.position = {}
        self.stats = []
        self.flow = []
        self.rhs = []
        self.info = []
        self.root_actions = {}
        self.tree((), None, None, 0, 0, (-1,-1), data.worlds)
        rr,cc,dd = zip(*[(r,c,d) for r,row in enumerate(self.flow) for c,d in row.items()])
        self.A = coo_matrix((dd,(rr,cc)), shape=(len(self.flow),len(self.columns))).tocsr()
        self.b = np.array(self.rhs)
        # [shift, metric, column] and [layout, shift, metric, column].
        self.layout_stats = np.stack(self.stats, axis=-1)
        self.total = self.layout_stats.mean(axis=0)

    def column(self, key):
        assert key not in self.position
        j = len(self.columns)
        self.position[key] = j
        self.columns.append(key)
        self.stats.append(np.zeros((len(self.data.layouts), len(POINTS), len(METRICS))))
        return j

    def flow_constraint(self, parent, actions):
        coefficients = {j:1. for j in actions}
        if parent is not None:
            coefficients[parent] = -1.
        self.flow.append(coefficients)
        self.rhs.append(float(parent is None))

    def tree(self, path, parent, side, rdelay, sdelay, bits, worlds):
        early,late = SERVICES[self.service]
        can_read = side is None or late is not None
        opts = list(MOTORS)
        if side is None:
            opts.append('side')
        if can_read:
            opts.extend('read'+str(j) for j,known in enumerate(bits) if known == -1)
        columns = {a:self.column(path+(a,)) for a in opts}
        if parent is None:
            self.root_actions = columns.copy()
        self.info.append((parent,columns,path,side,rdelay,sdelay,bits))
        self.flow_constraint(parent, columns.values())
        for a,j in columns.items():
            if a in MOTORS:
                self.terminal(path+(a,),j,worlds,side,rdelay,sdelay,a)
            elif a == 'side':
                for cue in (0,1):
                    subset = [w for w in worlds if self.data.branches[w[0],w[1],True,rdelay,0,'pass']['side']==cue]
                    self.tree(path+(a+'='+str(cue),),j,cue,rdelay,0,bits,subset)
            else:
                src = int(a[-1])
                for i,g,h in worlds:
                    self.stats[j][i,:,INDEX['reads']] += 1/8
                    self.stats[j][i,:,INDEX['loss']] += self.fee/8
                for val in (0,1):
                    subset = [w for w in worlds if w[2][src]==val]
                    b = list(bits)
                    b[src] = val
                    dr = early if side is None else 0
                    ds = late if side is not None else 0
                    self.tree(path+(a+'='+str(val),),j,side,rdelay+dr,sdelay+ds,tuple(b),subset)

    def terminal(self,path,column,worlds,side,rdelay,sdelay,route):
        # Given a named pixel signal, emit/omit is a separate decision. A missing
        # signal always incurs omission. Both possible names retain a column even
        # if a calibration split contains no such frame on this history.
        emit = {}
        for label in (0,1):
            yes = self.column(path+('label='+str(label),'emit'))
            no = self.column(path+('label='+str(label),'omit'))
            self.flow_constraint(column,(yes,no))
            emit[label] = yes
        points = np.asarray(POINTS)
        for i,g,hist in worlds:
            row = self.data.branches[i,g,side is not None,rdelay,sdelay,route]
            assert row['side'] == side
            elapsed = row['elapsed']
            self.stats[column][i,:,INDEX['time']] += elapsed/8
            self.stats[column][i,:,INDEX['loss']] += (elapsed+90)/8
            self.stats[column][i,:,INDEX['omitted']] += 1/8
            if not row['served'] or row['source'] < 0: continue
            by_pair = {(o['cargo'],o['open']):o for o in row['receipt']}
            for current in product((0,1),repeat=2):
                weight = np.where(np.array(current)==np.array(hist),1.-points,points).prod(axis=1)/16.
                for cargo in (0,1):
                    observation = by_pair[cargo,current[row['source']]]
                    y = observation['y']
                    if y < 0: continue
                    category = 'correct' if y==cargo and observation['eligible'] else 'wrong'
                    col = self.stats[emit[y]][i]
                    col[:,INDEX['omitted']] -= weight
                    col[:,INDEX[category]] += weight
                    col[:,INDEX['loss']] += weight*(-90 if category=='correct' else 90)

    def known(self,j):
        sol = linprog(self.total[j,INDEX['loss']], A_eq=self.A, b_eq=self.b,
                      bounds=(0,1),method='highs')
        assert sol.success,sol.message
        return sol.fun,sol.x

    def solve(self,values,forced,integer):
        n=len(self.columns)
        c=np.r_[np.zeros(n),1.]
        upper=np.ones(n+1)
        upper[-1]=np.inf
        lower=np.zeros(n+1)
        lower[-1]=-np.inf
        if forced!='*': lower[self.root_actions[forced]]=1
        matrix=hstack((csr_matrix(self.total[:4,INDEX['loss']]),-np.ones((4,1))),format='csr')
        equality=hstack((self.A,csr_matrix((len(self.b),1))),format='csr')
        if integer:
            constraints=LinearConstraint(vstack((equality,matrix)), np.r_[self.b,np.repeat(-np.inf,4)], np.r_[self.b,values])
            sol=milp(c,integrality=np.r_[np.ones(n,dtype=int),0],bounds=Bounds(lower,upper),
                     constraints=constraints,options={'time_limit':300.,'mip_rel_gap':0.})
        else:
            sol=linprog(c,A_ub=matrix,b_ub=values,A_eq=equality,b_eq=self.b,
                        bounds=list(zip(lower,upper)),method='highs')
        assert sol.x is not None, sol.message
        x=sol.x[:-1]
        assert np.max(np.abs(self.A@x-self.b))<1e-7 and np.max(matrix@sol.x-values)<1e-7
        if integer: assert np.max(np.abs(x-np.round(x)))<1e-7
        result={'maximum_regret':float(sol.fun),'solver_status':int(sol.status),'message':sol.message,'deterministic':integer,
                'corner_regrets':(self.total[:4,INDEX['loss']]@x-values).tolist()}
        if integer:result.update(lower_bound=float(sol.mip_dual_bound),relative_gap=float(sol.mip_gap),nodes=int(sol.mip_node_count))
        return result,x

    def vector_for_table(self,table):
        x=np.zeros(len(self.columns))
        for parent,cols,path,side,r,s,bits in self.info:
            if parent is not None and x[parent]<.5: continue
            key='/'.join('n' if v is None else str(v) for v in (side,r,s,*bits))
            a,allowed=table[key]
            x[cols[a]]=1.
            if a in MOTORS:
                for y in (0,1):
                    tail='emit' if allowed[y] else 'omit'
                    x[self.position[path+(a,'label='+str(y),tail)]]=1.
        assert np.max(np.abs(self.A@x-self.b))<1e-8
        return x

    def score(self,x):
        vals=self.total@x
        return [dict(zip(METRICS,map(float,row))) for row in vals]


def fit():
    data=Branches('fit')
    runs={}
    frozen={}
    for service,fee in CONDITIONS:
        key=f'{service}/{fee}'
        game=SequenceGame(data,service,fee)
        known=[game.known(i) for i in range(len(POINTS))]
        vertex=np.array([v[0] for v in known[:4]])
        values={};plo=None
        for root in ('*',*game.root_actions):
            ans,x=game.solve(vertex,root,False)
            values[root]=ans
            if root=='*':plo=x.copy()
        integer,det=game.solve(vertex,'*',True)
        assert integer['solver_status']==0
        assert abs(integer['maximum_regret']-max(integer['corner_regrets']))<1e-7
        def serial(x):
            return {'/'.join(game.columns[j]):float(q) for j,q in enumerate(x) if q>1e-12}
        frozen[key]={'generic_randomized':serial(plo),'best_deterministic':serial(det),
                     'known':{str(tuple(theta)):serial(k[1]) for theta,k in zip(POINTS,known)}}
        runs[key]={'realization_variables':len(game.columns),'flow_constraints':game.A.shape[0],
                   'reference':[(list(x),v[0]) for x,v in zip(POINTS,known)],'generic_lp':values,'best_deterministic_milp':integer}
        print(key, len(game.columns),values['*']['maximum_regret'],integer,flush=True)
    dump(HERE/'frozen_realizations.json',frozen)
    dump(HERE/'fit.json',{'scipy':scipy.__version__,'native_fitting_branches':len(data.branches),'conditions':runs,
                          'policy_sha256':sha256((HERE/'frozen_realizations.json').read_bytes()).hexdigest()})


def evaluate():
    native=Branches('test')
    training=Branches('fit')
    fit_result=json.loads((HERE/'fit.json').read_text())
    frozen=json.loads((HERE/'frozen_realizations.json').read_text())
    assert sha256((HERE/'frozen_realizations.json').read_bytes()).hexdigest()==fit_result['policy_sha256']
    reference=json.loads((STUDIES/'implementable_regret'/'frozen_policies.json').read_text())
    reported=json.loads((STUDIES/'implementable_regret'/'heldout.json').read_text())
    results={};worst=0.;aff=0.;delta=0.;checked=0
    for service,fee in CONDITIONS:
        key=f'{service}/{fee}'
        fit_row=fit_result['conditions'][key]
        published=reference[key]
        game=SequenceGame(native,service,fee)
        train_game=SequenceGame(training,service,fee)
        for r,z in fit_row['generic_lp'].items():
            delta=max(delta,abs(z['maximum_regret']-published['games'][r]['value']))
        def deserialize(obj):
            vec=np.array([obj.get('/'.join(k),0.) for k in game.columns])
            assert np.max(np.abs(game.A@vec-game.b))<1e-7
            return vec
        ours={k:deserialize(frozen[key][k]) for k in ('generic_randomized','best_deterministic')}
        policies={k:game.vector_for_table(v['actions']) for k,v in published['policies'].items()}
        ours['published_randomized']=sum(v['p']*policies[v['id']] for v in published['games']['*']['support'])
        for name,anchor in [('published_center','(0.25, 0.25)'),('published_zero','(0.0, 0.0)')]:
            ours[name]=policies[published['anchors'][anchor]]
        our_eval={k:game.score(v) for k,v in ours.items()}
        oracles=[]
        for j,theta in enumerate(POINTS[:7]):
            known_fit=policies[published['anchors'][str(tuple(theta))]]
            known_test=game.known(j)[0]
            known_fitted_score=game.score(known_fit)[j]['loss']
            oracles.append({'shift':list(theta),'fitted_aware':known_fitted_score,'test_hindsight':known_test})
            for k,external in [('published_randomized','minimax_*'),('published_center','center'),('published_zero','zero')]:
                for name,val in our_eval[k][j].items():
                    target=reported['tests'][key][j]['methods'][external]['means'][name]
                    worst=max(worst,abs(val-target))
                    checked+=1
        errs={}
        for name,v in our_eval.items():
            conditional=[row['loss']-r['fitted_aware'] for row,r in zip(v,oracles)]
            exact=[row['loss']-r['test_hindsight'] for row,r in zip(v[:4],oracles)]
            errs[name]={'worst_seven_vs_drift_aware_fit':max(conditional),
                        'worst_rectangle_vs_test_hindsight':max(exact),'excess_by_registered_shift':conditional,
                        'heldout':v[:7],'fitted':train_game.score(ours[name])[:7]}
            for pos,row in enumerate(v):
                lo,hi=POINTS[pos]
                for m in METRICS:
                    expect=v[0][m]+2*lo*(v[2][m]-v[0][m])+2*hi*(v[1][m]-v[0][m])
                    aff=max(aff,abs(expect-row[m]))
        results[key]={'models':errs, 'references':oracles}
    assert worst<1e-7 and delta<1e-7 and aff<1e-7,(worst,delta,aff)
    output={'policy_sha256':fit_result['policy_sha256'],'heldout_layouts':12,'heldout_branches':len(native.branches),
            'conditions':results,'root_games_checked':28,'maximum_abs_fit_vs_independent_game':delta,
            'external_shift_metric_comparisons':checked,'maximum_abs_replay_difference':worst,
            'maximum_error_vs_affine_interpolation':aff}
    dump(HERE/'results.json',output)
    for k,v in results.items():
        print(k,{n:round(x['worst_seven_vs_drift_aware_fit'],5) for n,x in v['models'].items()})
    print('max error',worst,'fit',delta,'affine',aff)
if __name__=='__main__':
    {'fit':fit,'score':evaluate}[sys.argv[1]]()
