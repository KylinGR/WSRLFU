"""A shared camera failure rate used twice can put worst regret inside the interval."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.optimize import linprog


def run(directory):
    # An initial camera is required. Conditional on its failure, stop and pay omission loss 1
    # or request another camera for .6. The two failures are independent conditional on p.
    p=np.linspace(0.,.5,1001)
    cost_stop=p
    cost_retry=.6*p+p**2
    payoff=np.stack([cost_stop,cost_retry])-np.minimum(cost_stop,cost_retry)
    def game(selected):
        A=payoff[:,selected].T
        s=linprog([0.,0.,1.],A_eq=[[1.,1.,0.]],b_eq=[1.],
                  A_ub=np.c_[A,-np.ones(A.shape[0])],b_ub=np.zeros(A.shape[0]),bounds=[(0.,1.),(0.,1.),(None,None)])
        assert s.success
        return s.x.tolist()
    endpoint=game([0,-1])
    dense=game(np.arange(len(p)))
    assert np.allclose(endpoint,[1.,0.,0.])
    # On [0,.4], p(.4-p) peaks at .2. On [.4,.5], p(p-.4) peaks at .5.
    assert np.allclose(dense,[5/9,4/9,1/45])
    assert abs(np.max(payoff[0])-.04)<1e-12
    out=dict(endpoint_solution=endpoint,true_regret_of_endpoint_solution=.04,interior_witness=.2,
             continuous_mixture=[5/9,4/9],analytic_value=1/45,independent_1001_point_lp=dense)
    (directory/"repeated_rate.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path(__file__).parent)
    run(p.parse_args().out)
