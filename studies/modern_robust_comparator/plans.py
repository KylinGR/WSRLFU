"""Compile all componentwise-efficient pure feedback tables from a finite observation tree."""
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sequence_policy_audit'))
from evaluate import SequenceGame, Branches, CONDITIONS, POINTS, INDEX, METRICS


def pareto(options):
    if len(options)<2:return options
    C=np.array([v[0] for v in options]).round(10)
    order=np.lexsort((np.arange(len(C)),C[:,3],C[:,2],C[:,1],C[:,0]))
    archive=np.empty((len(order),3))
    saved=[]
    for i in order:
        coords=C[i,1:]
        if len(saved) and np.any(np.all(archive[:len(saved)]<=coords,axis=1)):
            continue
        archive[len(saved)]=coords
        saved.append(i)
    return [options[i] for i in saved]


def compile_plans(game):
    outcomes=game.total[:4,INDEX['loss']].T
    children={}; frontiers={}; peak=0; visited=0
    for row in reversed(range(game.A.shape[0])):
        terms=game.A.getrow(row)
        moves=terms.indices[terms.data==1]
        parents=terms.indices[terms.data==-1]
        possibilities=[]
        for j in moves:
            options=[(outcomes[j],(int(j),))]
            for child in children.get(j,[]):
                options=[(z+y,seq+seq2) for z,seq in options for y,seq2 in frontiers[child]]
                peak=max(peak,len(options))
                options=pareto(options)
            possibilities.extend(options)
        visited+=len(possibilities)
        frontiers[row]=pareto(possibilities)
        if len(parents):children.setdefault(parents[0],[]).append(row)
    plans=np.zeros((len(frontiers[0]),len(game.columns)))
    for i,(cost,ids) in enumerate(frontiers[0]):
        plans[i,list(ids)]=1.
        assert np.max(np.abs(outcomes.T@plans[i]-cost))<1e-7
        assert np.max(np.abs(game.A@plans[i]-game.b))<1e-7
    return plans,{'nondominated':len(plans),'largest_cartesian_stage':peak,'candidate_subtrees_after_local_pruning':visited,
                  'realization_columns':plans.shape[1],'row_count':game.A.shape[0]}


if __name__=='__main__':
    for s,f in CONDITIONS:
        g=SequenceGame(Branches('fit'),s,f);pl,info=compile_plans(g);print(s,f,info,flush=True)
