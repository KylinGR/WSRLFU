"""Optional native-venv replay of the official solver, including all off-policy but calibrated public histories."""
from pathlib import Path
import json,pomdp_py
from planning import get_roots
from search import solve_pouct
H=Path(__file__).resolve().parent
def main():
    bank=json.loads((H/'fit_records.json').read_bytes());plans=json.loads((H/'plans.json').read_bytes());tested=0;different=[]
    for prior in (.5,.875):
        for contract in ('signed','forecast'):
            roots=get_roots(bank,prior,contract)
            for budget in (512,4096):
                reference=plans[str(prior)]['pouct'+str(budget)+'_'+contract];fresh=solve_pouct(roots,budget)
                for history,a in reference.items():
                    tested+=1
                    if fresh[history]!=a:different.append([prior,contract,budget,history,a,fresh[history]])
    assert not different,different
    print(pomdp_py.POUCT.__module__+'.'+pomdp_py.POUCT.__name__,tested,'public histories matched')
if __name__=='__main__':main()
