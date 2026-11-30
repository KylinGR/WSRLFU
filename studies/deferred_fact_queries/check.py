from fractions import Fraction
from itertools import combinations,product
from pathlib import Path
import json
# Exact finite worlds. One unresolved site's two pure actions misroute opposite records.
def attest(k,p):
    bits=tuple(product((0,1),repeat=k));full=set(range(k));tests=0;rows=[]
    for m in range(k+1):
        worst_det=[];worst_rand=[]
        for subset in combinations(range(k),m):
            hidden=sorted(full-set(subset))
            # Sum per-state losses of one fixed deterministic prescription for the unresolved leaves.
            det=max(sum((p[i] for i in hidden if theta[i]!=0),Fraction(0)) for theta in bits)
            # For randomized guessing, the maximum over a binary vector may choose each coordinate
            # independently. Compute the minimax over a three-point per-site probability grid.
            local=[max(x,1-x) for x in (Fraction(0),Fraction(1,2),Fraction(1))]
            rand=sum((p[i]*min(local) for i in hidden),Fraction(0))
            residual=sum((p[i] for i in hidden),Fraction(0))
            assert det==residual and rand==residual/2
            worst_det.append(det);worst_rand.append(rand);tests+=1
        analytic=sum(sorted(p,reverse=True)[m:],Fraction(0))
        assert min(worst_det)==analytic and min(worst_rand)==analytic/2
        rows.append([m,str(min(worst_det)),str(min(worst_rand))])
    return {'worlds':len(bits),'audited_read_subsets':tests,'rows_reads_deterministic_randomized':rows}
def main():
    rows={}
    for k in range(1,9):
        rows[str(k)]={'balanced':attest(k,[Fraction(1,k)]*k),
                      'unequal':attest(k,[Fraction(i+1,k*(k+1)//2) for i in range(k)])}
    (Path(__file__).parent/'exact.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('checked unknown worlds and all read subsets for k=1,...,8 in two distributions')
if __name__=='__main__':main()
