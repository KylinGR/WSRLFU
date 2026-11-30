"""Re-fit both-inspection planning, recompute all held-out costs and bootstrap intervals."""
from itertools import product
import json
from policy import HERE,PROFILE,MODES,ORDERS,train,evaluate,interval

def read(name):return json.loads((HERE/name).read_bytes())
def main():
    fit=read('fit_table.json');test=read('test_table.json');frozen=read('plans.json')
    assert len(fit)==12*8 and len(test)==30*8 and all(len(t)==15 for t in fit+test)
    plans={f'{prof}/{prior}/{order}/{mode}':train(fit,w,prior,order,mode)
           for (prof,w),prior,order,mode in product(PROFILE.items(),(.5,.875),ORDERS,MODES)}
    assert plans==frozen
    estimates={};contrasts={}
    for prof,weights in PROFILE.items():
        for trained in dict.fromkeys(('quiet',prof)):
            for prior,order in product((.5,.875),ORDERS):
                k=f'{prof}/trained_{trained}/{prior}/{order}'
                vals={m:evaluate(test,plans[f'{trained}/{prior}/{order}/{m}'],weights,prior,order) for m in MODES}
                estimates[k]=vals;contrasts[k]={m:interval(vals[m]['losses'],vals['adaptive']['losses']) for m in MODES if m!='adaptive'}
    assert dict(estimates=estimates,contrasts=contrasts)==read('results.json')
    print('Refitted',len(plans),'frozen policies. All secondary and primary paired results reproduced.')
    print(contrasts['mixed/trained_mixed/0.5/signed']['one_check'])

if __name__=='__main__':main()
