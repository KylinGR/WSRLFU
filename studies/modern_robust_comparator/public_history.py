"""Public-history-state MDP for genuine native branch-and-bound on primitive inspections."""
from itertools import product
import numpy as np
from plans import INDEX

GAMMA=.9


def history_model(game):
    # Index by complete readable symbols; merge only histories with the same
    # elapsed service state, side signal and disclosed dated bits.
    rep={}; statepaths={}
    for _, actions, path, side, rd, sd, bits in game.info:
        key=(side,rd,sd,bits)
        statepaths[path]=key
        rep.setdefault(key,(actions,path))
    keys=list(rep);index={k:i for i,k in enumerate(keys)}
    cost=game.total[:4,INDEX['loss']].T
    def mass(path):
        old={int(p[4]):int(p[-1]) for p in path if p.startswith('read')}
        rds=0; signal=-1
        for p in path:
            if p.startswith('side'):
                signal=int(p[-1]);break
            rds+= {'late12':0,'free-clock':0,'dock-only':4}[game.service]
        return np.mean([all(h[s]==v for s,v in old.items()) and
                        (signal==-1 or game.data.branches[i,g,True,rds,0,'pass']['side']==signal)
                        for i,g,h in game.data.worlds])
    ports=[]; actions_by_state=[]
    for key in keys:
        actions,path=rep[key]; level=len(path); reach=mass(path); assert reach>0
        opts=[];final=[]
        for a,c in actions.items():
            if a in ('pass','descend','wait'):
                for sig in product((0,1),repeat=2):
                    which=tuple(game.position[path+(a,'label='+str(y),'emit' if s else 'omit')] for y,s in enumerate(sig))
                    v=(cost[c]+sum(cost[j] for j in which))/reach
                    final.append((a,sig,v))
            else:
                children=[]
                for y in (0,1):
                    p2=path+(a+'='+str(y),)
                    children.append((index[statepaths[p2]],mass(p2)/reach))
                assert abs(sum(v for _,v in children)-1)<1e-8
                opts.append(((a,None),children,cost[c]/reach))
        # Physically legal terminal response choices are priced before pruning;
        # a weakly-dominated terminating action has no useful future information.
        for j,(a,s,v) in enumerate(final):
            if any(np.max(w-v)<=1e-9 and (np.min(w-v)<-1e-9 or k<j) for k,(_,_,w) in enumerate(final) if k!=j):
                continue
            opts.append(((a,s),[(len(keys),1.)],v))
        ports.append([(o,d, -v/GAMMA**level) for o,d,v in opts])
        actions_by_state.append([o for o,d,v in opts])
    S=len(keys)+1; A=max(map(len,ports))
    P=np.zeros((4,S,A,S));R=np.zeros_like(P)
    for i,opts in enumerate(ports):
        for j in range(A):
            o,d,v=opts[j%len(opts)]
            for dest,prob in d:
                P[:,i,j,dest]=prob
                R[:,i,j,dest]=v
    P[:,-1,:,-1]=1
    return P,R,statepaths,index,actions_by_state


def export_history_policy(game,model,policy):
    P,R,paths,index,allowed=model
    x=np.zeros(len(game.columns))
    for parent,acts,path,side,rd,sd,bits in game.info:
        if parent is not None and x[parent] < .5:continue
        i=index[paths[path]];a,s=allowed[i][policy[i]%len(allowed[i])]
        x[acts[a]]=1.
        if s is not None:
            for y,sign in enumerate(s):
                x[game.position[path+(a,'label='+str(y),'emit' if sign else 'omit')]]=1.
    assert np.max(abs(game.A@x-game.b))<1e-8
    return x
