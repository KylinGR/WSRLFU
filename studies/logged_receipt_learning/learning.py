"""One observed-row interface for fitted finite decision trees, importance weighting, and original POUCT."""
from collections import defaultdict,Counter
from itertools import product
import hashlib,math,random
A=('pass','wait','descend')
def read_rule(rows):
    rule={'-1':-1}
    for c in (0,1):
        r=[z for z in rows if z['obs']==c and z['ok']]
        hits=sum(z['witness']==c for z in r)
        rule[str(c)]=c if (hits+1)/(len(r)+2)>.5 else -1
    return rule
def price(z,validator):
    ans=validator.get(str(z['obs']),-1)
    pen=90 if not z['ok'] or ans<0 else 0 if ans==z['witness'] and ans==z['obs'] else 180
    return z['seconds']+pen
def mean(xs):return sum(xs)/len(xs)
def choose_action(rule,front,side=-1):
    plan=rule['front'].get(str(front),{'first':'pass'});first=plan['first']
    return first,plan.get('next',{}).get(str(side),'pass') if first=='side' else first
def candidates(symbols,mode):
    for a in A:yield a,{}
    if mode=='direct':return
    for chosen in product(A,repeat=(1 if mode=='blind' else len(symbols))):
        if not chosen:continue
        yield 'side',{s:(chosen[0] if mode=='blind' else chosen[j]) for j,s in enumerate(symbols)}
def dp_cell(rows,vr,mode,ips=False):
    sx=sorted({r['side'] for r in rows if r['path'].startswith('s_')})
    by=defaultdict(list);counts=Counter()
    for z in rows:
        side=z['path'].startswith('s_');by[z['path'],z['side'] if side else -2].append(z)
        if side:counts[z['side']]+=1
    values=[];neff=[]
    for root,continuation in candidates(sx,mode):
        if root=='side' and (not sx or any(not by['s_'+continuation[s],s] for s in sx)):continue
        if root!='side' and not by[root,-2]:continue
        if ips:
            matched=[z for z in rows if (z['path']==root if root!='side' else z['path'].startswith('s_') and z['path']=='s_'+continuation[z['side']])]
            weights=[1/(z['p_root']*z['p_second']) for z in matched];n=sum(weights)
            risk=sum(w*price(z,vr) for w,z in zip(weights,matched))/n;ess=n*n/sum(w*w for w in weights)
        elif root=='side':
            risk=sum(counts[s]/sum(counts.values())*mean([price(z,vr) for z in by['s_'+continuation[s],s]]) for s in sx);ess=None
        else:risk=mean([price(z,vr) for z in by[root,-2]]);ess=None
        values.append((risk,root,continuation));neff.append(ess)
    if not values:return {'first':'pass','next':{}},{'candidate_count':0}
    i=min(range(len(values)),key=lambda j:(values[j][0],j));score,root,next_=values[i]
    return {'first':root,'next':{str(k):v for k,v in next_.items()}},{'candidate_count':len(values),'estimated_loss':score,'selected_ess':neff[i],'eligible_actions':{str(k):len(v) for k,v in sorted(by.items()) if v},'side_symbol_counts':dict(counts)}
def pouct_cell(rows,vr):
    import pomdp_py as pom
    by=defaultdict(list);sides=[]
    for z in rows:
        is_side=z['path'].startswith('s_');s=z['side'] if is_side else -2
        by[s,z['path'].removeprefix('s_')].append(price(z,vr))
        if is_side:sides.append(s)
    actions={k:pom.SimpleAction(k) for k in (*A,'side')}
    class State(pom.State):
        def __init__(self,s):self.s=s
    states={s:State(s) for s in (-2,*sorted(set(sides)))}
    feasible={s:[a for a in A if by[s,a]] for s in states}
    if sides and all(feasible[s] for s in set(sides)):feasible[-2].append('side')
    class Dist(pom.GenerativeDistribution):
        def __init__(self,s):self.s=s
        def random(self):return states[self.s]
    class Menu(pom.RolloutPolicy):
        def get_all_actions(self,state=None,history=None):return tuple(actions[a] for a in feasible[state.s])
        def rollout(self,state,history=None):
            pref='side' if state.s==-2 else ('wait' if state.s==1 else 'descend')
            return actions[pref if pref in feasible[state.s] else feasible[state.s][0]]
    class Gen(pom.BlackboxModel):
        def sample(self,state,action):
            if action.name=='side':
                s=random.choice(sides);return states[s],pom.SimpleObservation(s),0.,1
            # Actual total post-front duration plus signed terminal loss is charged once, at physical completion.
            return state,pom.SimpleObservation('end'),-random.choice(by[state.s,action.name]),32
    q={};menu=Menu();gen=Gen()
    for s in states:
        if not feasible[s]:continue
        random.seed(1892200001+s)
        ag=pom.Agent(Dist(s),policy_model=menu,blackbox_model=gen)
        search=pom.POUCT(max_depth=4,discount_factor=1.,num_sims=4096,exploration_const=90.,rollout_policy=menu)
        q[s]=search.plan(ag).name;assert search.last_num_sims==4096
    return {'first':q.get(-2,'pass'),'next':{str(s):q[s] for s in q if s!=-2}}
def train(rows,method):
    vr=read_rule(rows);front={};info={};base=defaultdict(list)
    for r in rows:base[r['front']].append(r)
    for f,subset in base.items():
        if f==-1:front[str(f)]={'first':'pass','next':{}};continue
        if method=='pouct':front[str(f)]=pouct_cell(subset,vr);continue
        if method in ('always_pass','always_descend'):
            front[str(f)]={'first':method.split('_')[1],'next':{}};continue
        if method=='rule':
            front[str(f)]={'first':'side','next':{'1':'wait','0':'descend','-1':'pass'}};continue
        mode={'dp':'sighted','snips':'sighted','blind':'blind','direct':'direct'}[method]
        front[str(f)],info[str(f)]=dp_cell(subset,vr,mode,method=='snips')
    return dict(front=front,validator=vr,diagnostics=info)
