"""Compare fitted proof reliability to actual support among original issued reports."""
from collections import defaultdict
from math import prod
from diagnose import KEYS,POLICIES,ORDERS,Planner,load,original,proofs,write
def run():
    data=load('action_statistics');fit=load('fit');model=Planner(fit);table={}
    for policy in POLICIES:
        groups=defaultdict(lambda:[0,0,0.])
        for row in data['test']:
            for q in ORDERS:
                path,status=original(model.actor(q,row['front'],row['meters'],policy),q,row)
                if status=='defer':continue
                cert=proofs(q,row['token'],path)[0]
                pattern=''.join(row['token'][KEYS.index(k)] for k in cert)
                probability=prod(fit['cert_ok'][s] for s in pattern)
                for key in (pattern,'all_issued'):
                    groups[key][0]+=1;groups[key][1]+=status=='supported';groups[key][2]+=probability
        table[policy]={k:dict(issued=n,supported=s,model_mean=p/n,realized=s/n,predicted_minus_realized=(p-s)/n) for k,(n,s,p) in groups.items()}
    write('conditional_reliability',table);print(table['contingent'])
if __name__=='__main__':run()
