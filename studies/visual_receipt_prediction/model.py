"""Local costs of obtaining the next qualified receipt from physical interactions."""
import argparse,json
from pathlib import Path
import numpy as np

ACTIONS=('pass','wait','descend','s_pass','s_wait','s_descend')


def arrays(bank,feats,prior):
    keys=sorted({(r['pass']['lead'],r['pass']['i']) for r in bank})
    lookup={(tree['pass']['lead'],tree['pass']['i'],tree['pass']['t']):i for i,tree in enumerate(bank)}
    frames=[];prices=[];supported=[];bits=[]
    for lead,layout in keys:
        indices=[lookup[lead,layout,t] for t in [0,1]]
        # The primary acquisition audit separately counts identically rendered histories.
        assert np.array_equal(feats[indices[0]],feats[indices[1]])
        frames.append(feats[indices[0]])
        pair=[bank[i] for i in indices]
        bits.append((pair[0]['pass']['front'],pair[0]['s_pass']['side']))
        values=[];prob=[]
        for a in ACTIONS:
            ls=[];rs=[]
            for tree in pair:
                row=tree[a]
                correct=bool(row['ok'] and row['obs']==row['t'] and row['source'])
                penalty=90 if not row['ok'] or row['obs']==-1 else 0 if correct else 180
                ls.append(row['time']+penalty);rs.append(correct)
            values.append(np.average(ls,weights=[1-prior,prior]));prob.append(np.average(rs,weights=[1-prior,prior]))
        prices.append(values);supported.append(prob)
    return np.array(keys),np.array(frames),np.array(prices),np.array(supported),np.array(bits)


def fit_and_test(cal,ev,prior):
    ck,cf,cl,cs,cb=arrays(*cal,prior)
    ek,ef,el,es,eb=arrays(*ev,prior)
    def neighbors(key,frame,mask,side):
        dist=1-cf[:,0]@frame[0]
        if side:dist+=1-cf[:,1]@frame[1]
        cand=np.flatnonzero(mask & (ck[:,0]==key[0]))
        return cand[np.argsort(dist[cand],kind='stable')[:5]]

    # Each calibration label for prospective acquisition was obtained without fitting to its own layout.
    future=[]
    for i,(key,frame) in enumerate(zip(ck,cf)):
        ns=neighbors(key,frame,ck[:,1]!=key[1],True)
        a=np.argmin(cl[ns,3:].mean(axis=0))+3
        future.append(cl[i,a])
    future=np.asarray(future);all_rows=np.ones(len(ck),dtype=bool)
    rows=[]
    for i,(key,frame) in enumerate(zip(ek,ef)):
        root=neighbors(key,frame,all_rows,False)
        costs=cl[root].mean(axis=0)
        direct=int(np.argmin(costs[:3]))
        blind=int(3+np.argmin(costs[3:]))
        plan_to_look=bool(future[root].mean()<costs[direct])
        # Opening the paid side frame is restricted to branches that simulate purchasing it.
        def side_continuation():
            side=neighbors(key,frame,all_rows,True)
            return int(3+np.argmin(cl[side,3:].mean(axis=0)))
        actions={'direct':direct,'blind_forced':blind,'sighted_forced':side_continuation(),
                 'optional_blind':blind if costs[blind]<costs[direct] else direct,
                 'optional_sighted':side_continuation() if plan_to_look else direct}
        pred=int(cb[root,1].mean()>=.5)
        rows.append(dict(lead=int(key[0]),layout=int(key[1]),front_bit=int(eb[i,0]),side_bit=int(eb[i,1]),
            front_predicts_side=pred, policies={m:dict(action=ACTIONS[a],cost=float(el[i,a]),support=float(es[i,a])) for m,a in actions.items()}))
    metrics={m:{k:float(np.mean([r['policies'][m][k] for r in rows])) for k in ['cost','support']} for m in actions}
    masked=[r for r in rows if r['front_bit']==0]
    return dict(rows=rows,means=metrics,masked_front_accuracy=sum(r['front_predicts_side']==r['side_bit'] for r in masked),
        masked_front_total=len(masked),masked_front_majority=max(sum(r['side_bit']==s for r in masked) for s in (0,1)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('fitbank',type=Path);p.add_argument('fitfeatures',type=Path)
    p.add_argument('evalbank',type=Path);p.add_argument('evalfeatures',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    def load(b,f):
        return json.loads(b.read_bytes()),np.load(f)['features']
    fit=load(a.fitbank,a.fitfeatures);test=load(a.evalbank,a.evalfeatures)
    out={str(pr):fit_and_test(fit,test,pr) for pr in [.875,.5]}
    a.output.write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n')
    print(out['0.875']['means'],out['0.875']['masked_front_accuracy'],out['0.875']['masked_front_total'])
