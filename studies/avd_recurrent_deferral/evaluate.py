"""Fit an abstention gate on disjoint physical training houses; adjudicate sealed held-out trajectories."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import gzip,hashlib,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from rollout import save,unpack,gate_choice
from official_jobs import geometry
GRID=(0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99,1.)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Labels:
    def __init__(self,path):self.path=path
    @lru_cache(maxsize=32)
    def scene(self,s):return json.loads((self.path/s/'annotations_new.json').read_bytes())
    def result(self,room,obj,frame):
        return 'correct' if geometry(self.scene(room)[frame],obj) else 'wrong'
def outcome(record,labels,first=False):
    grp,j,obj,fr,room=record['ticket'];offer=record['first']
    if first and offer:return labels.result(room,obj,offer['frame']),offer['step']
    t=record['events'];return (labels.result(room,obj,t[-1][0]) if t[-1][2]==0 else 'open'),len(t)
def model_fit(x,y):
    y=np.asarray(y,dtype=float);x=np.asarray(x,dtype=float);avg=x.mean(0);s=x.std(0);s[s<1e-12]=1.;z=(x-avg)/s
    def loss(w):
        score=z@w[:-1]+w[-1];res=expit(score)-y
        val=np.sum(np.logaddexp(0.,score)-y*score)+.5*(w[:-1]@w[:-1])
        return val,np.r_[z.T@res+w[:-1],res.sum()]
    if len(set(y))==1:
        w=np.zeros(z.shape[1]+1);w[-1]=np.log((.5+y.sum())/(.5+len(y)-y.sum()))
    else:
        sol=minimize(loss,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-8})
        assert sol.success;w=sol.x
    return dict(mean=avg.tolist(),scale=s.tolist(),coefficients=w[:-1].tolist(),intercept=float(w[-1]))
def predicted(m,x):
    z=(x-m['mean'])/m['scale'];return expit(z@m['coefficients']+m['intercept'])
def fit(data,work,out):
    traj=unpack(work/'train_traces.json.gz')['once'];labels=Labels(data)
    baseline=[];alternate=[];fitidx=[];X=[];y=[];houses=[];confidence=[]
    for i,r in enumerate(traj):
        grp,j,obj,fr,room=r['ticket'];base=outcome(r,labels,True);alternative=outcome(r,labels)
        baseline.append(base);alternate.append(alternative)
        if r['first']:
            fitidx.append(i);X.append(r['first']['predictors']);y.append(int(base[0]=='correct'));houses.append(room.rsplit('_',1)[0])
            confidence.append(r['first']['raw_confidence'])
    X=np.asarray(X);y=np.asarray(y);houses=np.array(houses);cv=np.zeros(len(y));fold={}
    for h in np.unique(houses):
        train=houses!=h;assert np.any(train) and not np.any(houses[train]==h)
        m=model_fit(X[train],y[train]);cv[~train]=predicted(m,X[~train]);fold[h]=dict(train=int(train.sum()),held=int((~train).sum()))
    def selfit(vals,cut):
        byidx=dict(zip(fitidx,vals));choices=[bool(r['first'] and r['first']['eligible'] and byidx[i]<cut) for i,r in enumerate(traj)]
        results=[alternate[i] if use else baseline[i] for i,use in enumerate(choices)]
        return dict(correct=sum(o=='correct' for o,s in results),wrong=sum(o=='wrong' for o,s in results),
            open=sum(o=='open' for o,s in results),actions=sum(s for o,s in results),deferrals=sum(choices))
    def select(x):
        scores={str(c):selfit(x,c) for c in GRID}
        def rank(c):
            a=scores[str(c)];return a['correct'],-a['wrong'],-a['actions'],-c
        return max(GRID,key=rank),scores
    primary,lgrid=select(cv);detector,dgrid=select(confidence)
    eligible=np.array([bool(traj[i]['first']['eligible']) for i in fitidx])
    after=np.array([float(alternate[i][0]=='correct') for i in fitidx])
    cv_after=np.zeros(len(y))
    for h in np.unique(houses):
        mask=(houses!=h)&eligible
        cv_after[houses==h]=predicted(model_fit(X[mask],after[mask]),X[houses==h])
    gains=cv_after-cv
    gain_grid=(-.25,-.10,0.,.05,.10,.20,.30,1.)
    value_scores={str(c):selfit(-gains,-c) for c in gain_grid}
    def rank_gain(c):
        v=value_scores[str(c)];return v['correct'],-v['wrong'],-v['actions'],c
    vcut=max(gain_grid,key=rank_gain)
    result=dict(value_cutoff=vcut,value_model=model_fit(X[eligible],after[eligible]),train_value_cv_grid=value_scores,primary_cutoff=primary,detector_cutoff=detector,logistic=model_fit(X,y),home_folds=fold,training_homes=sorted(set(houses)),
        counts=dict(episodes=len(traj),author=sum(r['ticket'][0]=='author' for r in traj),addition=sum(r['ticket'][0]=='added' for r in traj),
                    first_offers=len(X),correct_first_offer=int(y.sum()),incorrect_first_offer=int(len(y)-y.sum())),
        train_logistic_cv_grid=lgrid,train_detector_grid=dgrid,training_trajectory_sha256=digest(work/'train_traces.json.gz'))
    assert not set(result['training_homes'])&{'Home_010','Home_015'}
    save(out,result);print('frozen cutoffs',primary,detector,'train',result['counts'],flush=True)

def score_test(data,work,fitfile,original,out):
    allruns=unpack(work/'test_traces.json.gz');base=allruns['never'];once=allruns['once'];labels=Labels(data);fit=json.loads(fitfile.read_bytes())
    ref=unpack(original);metric={};examples={};raw={}
    for mode,runs in allruns.items():
        tab=defaultdict(Counter);transitions=defaultdict(Counter);extra=defaultdict(list);samples={}
        for i,(r,rr,prop) in enumerate(zip(runs,base,once)):
            assert r['ticket']==rr['ticket']==prop['ticket'];suite,j,obj,initial,room=r['ticket'];events=r['events'];br=rr['events']
            if mode=='never':
                n=ref[room+'/'+str(obj)];pos=n['names'].index(initial);rrr=n['paths'][str(pos)][:len(events)]
                decoded=[[n['names'][v],act,act,None if dest<0 else n['names'][dest]] for v,act,dest in rrr]
                assert events==decoded,(suite,j,room)
            o,steps=outcome(r,labels);before,nbase=outcome(rr,labels)
            first=r['first'];deferred=bool(first and first['chosen_deferral'])
            if first:
                assert first['frame']==rr['first']['frame'] and first['step']==rr['first']['step']
                d,p=gate_choice(mode,first['raw_confidence'],first['predictors'],fit)
                assert deferred==bool(d and first['eligible'])
            assert events==(prop['events'] if deferred else br),(mode,suite,j)
            cell=dict(assigned=1,correct=int(o=='correct'),wrong=int(o=='wrong'),open=int(o=='open'),actions=steps,first_sign=bool(first),
                deferrals=deferred,original_correct=int(before=='correct'),correct_gained=int(before!='correct' and o=='correct'),
                correct_lost=int(before=='correct' and o!='correct'),extra_actions=steps-nbase)
            for k in ('all',suite,room,'target/'+str(obj),room+'/target/'+str(obj)):
                tab[k].update(cell);transitions[k][before+'_to_'+o]+=1
                if deferred:extra[k].append(steps-nbase)
            if before!=o:
                tag=before+'_to_'+o
                if tag not in samples:samples[tag]=dict(suite=suite,index=j,room=room,obj=obj,original_steps=nbase,new_steps=steps,
                        raw_detector=first['raw_confidence'],policy_gate_score=first['learned_probability'])
        value={}
        for k,v in tab.items():
            v['precision_on_signed']=v['correct']/max(1,v['correct']+v['wrong']);v['mean_actions']=v['actions']/v['assigned']
            value[k]=dict(counts=v,transitions=transitions[k],median_extra_actions_on_deferred=float(np.median(extra[k])) if extra[k] else None)
        metric[mode]=value;examples[mode]=samples
        a=tab['all'];print(mode,a['correct'],a['wrong'],a['open'],a['actions'],a['deferrals'],a['correct_gained'],a['correct_lost'],flush=True)
    b=metric['never']['all']['counts'];assert (b['correct'],b['wrong'],b['open'])==(352,35,213)
    save(out,dict(metrics=metric,first_changed_cases=examples,fit_sha256=digest(fitfile),test_trace_sha256=digest(work/'test_traces.json.gz'),
                  baseline_source_sha256=digest(original)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('stage','data','work','out'):p.add_argument(k,type=str if k=='stage' else Path)
    p.add_argument('--fit',type=Path);p.add_argument('--original',type=Path);a=p.parse_args()
    if a.stage=='fit':fit(a.data,a.work,a.out)
    elif a.stage=='test':score_test(a.data,a.work,a.fit,a.original,a.out)
    else:p.error('Choose fit or test.')
