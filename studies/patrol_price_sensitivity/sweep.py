"""Change prices and misreading probability while preserving sensing rights."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'archive_permission_value'))
from run import Branches, SequenceGame, INDEX, POINTS, allowed, known_policy, hidden_policy, save_vector, load_vector

SERVICES=('free-clock','late12')
FEES=(0,8,16)
OMIT=(45,90,180)
WRONG=(90,180,360)
NOISE=(0.,.15)
METHODS=('both','both_early_only','both_late_only','deterministic')


def write(name,d):
    (HERE/name).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')


class SensorGame(SequenceGame):
    def __init__(self,branches,service,noise):
        self.noise=noise
        super().__init__(branches,service,0)

    def terminal(self,path,column,worlds,side,rdelay,sdelay,route):
        emit={}
        for label in (0,1):
            yes=self.column(path+('label='+str(label),'emit'))
            no=self.column(path+('label='+str(label),'omit'))
            self.flow_constraint(column,(yes,no))
            emit[label]=yes
        rates=np.array(POINTS)
        for i,wing,historical in worlds:
            row=self.data.branches[i,wing,side is not None,rdelay,sdelay,route]
            assert row['side']==side
            self.stats[column][i,:,INDEX['time']]+=row['elapsed']/8
            self.stats[column][i,:,INDEX['omitted']]+=1/8
            if not row['served'] or row['source']<0:continue
            for cam in (0,1):
                h=historical[row['source']]
                flip=rates[:,row['source']]
                likelihood=1-flip if cam==h else flip
                for ob in [s for s in row['receipt'] if s['open']==cam and s['y']>=0]:
                    for received,nprob in [(ob['y'],1-self.noise),(1-ob['y'],self.noise)]:
                        if not nprob:continue
                        weight=likelihood*nprob/16
                        category='correct' if received==ob['cargo'] and ob['eligible'] else 'wrong'
                        self.stats[emit[received]][i,:,INDEX[category]]+=weight
                        self.stats[emit[received]][i,:,INDEX['omitted']]-=weight

    def prices(self,fee,m,w):
        i=INDEX
        self.total[:,i['loss']]=self.total[:,i['time']]+fee*self.total[:,i['reads']]+m*self.total[:,i['omitted']]+w*self.total[:,i['wrong']]


def solve_integer(game,oracle):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix, hstack, vstack
    import warnings
    C=game.total[:4,INDEX['loss']]
    equality=hstack((game.A,csr_matrix((len(game.b),1))),format='csr')
    upper=hstack((csr_matrix(C),-np.ones((4,1))),format='csr')
    n=len(game.columns)
    constraint=LinearConstraint(vstack((equality,upper)), np.r_[game.b,np.repeat(-np.inf,4)],np.r_[game.b,oracle])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=RuntimeWarning)
        sol=milp(np.r_[np.zeros(n),1.],integrality=np.r_[np.ones(n),0],bounds=Bounds(np.r_[np.zeros(n),-np.inf],np.r_[np.ones(n),np.inf]),constraints=constraint,options={'mip_rel_gap':0.,'mip_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9,'time_limit':300.})
    assert sol.success and sol.status==0,sol.message
    x=np.rint(sol.x[:-1])
    assert np.max(abs(game.A@x-game.b))==0 and np.max(abs(sol.x[:-1]-x))<1e-6
    attained=float(np.max(C@x-oracle))
    assert abs(attained-sol.mip_dual_bound)<1.e-6,(attained,sol.mip_dual_bound)
    return attained, float(sol.mip_dual_bound),x


def key(s,q,f,m,w):
    return f'{s}/{q:.2f}/{f}/{m}/{w}'


def run(stage):
    branches=Branches('fit' if stage=='fit' else 'test')
    if stage=='test':
        frozen=json.loads((HERE/'frozen.json').read_bytes())
        assert frozen['protocol']==sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()
    else:
        frozen={'protocol':sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),'games':{}}
    results={}
    for s,q in product(SERVICES,NOISE):
        game=SensorGame(branches,s,q)
        masks={n:allowed(game,'both' if n=='deterministic' else n) for n in METHODS}
        for f,m,w in product(FEES,OMIT,WRONG):
            game.prices(f,m,w)
            k=key(s,q,f,m,w)
            if stage=='fit':
                informed=[known_policy(game,masks['both'],j) for j in range(7)]
                oracle=np.array([v for v,_ in informed[:4]])
                record={'reference':[save_vector(game,x) for _,x in informed], 'methods':{}}
                for name in METHODS:
                    if name=='deterministic':
                        v,lo,x=solve_integer(game,oracle)
                    else:
                        info,x=hidden_policy(game,masks[name],oracle)
                        v=info['regret'];lo=info['verified_lower']
                    record['methods'][name]=dict(policy=save_vector(game,x),fit=v,bound=lo)
                frozen['games'][k]=record
            else:
                r=frozen['games'][k]
                C=game.total[:7,INDEX['loss']]
                oracle=np.array([C[j]@load_vector(game,d,masks['both']) for j,d in enumerate(r['reference'])])
                results[k]={}
                for name in METHODS:
                    arm=r['methods'][name]
                    x=load_vector(game,arm['policy'],masks[name])
                    vals=C@x-oracle
                    results[k][name]=dict(fit=arm['fit'],peak=float(max(vals)),shifts=vals.tolist())
    if stage=='fit':
        write('frozen.json',frozen)
    else:
        write('results.json',dict(policy_sha256=sha256((HERE/'frozen.json').read_bytes()).hexdigest(),games=results))
    print(stage,'complete',len(results) if results else len(frozen['games']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('fit','test'));run(p.parse_args().stage)
