"""Independent endpoint/denominator and sampling checks. Does not import the analysis."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ACTIONS = ('pass','wait','descend','s_pass','s_wait','s_descend')
DELTAS = (0., .05, .1, .25, .5, .75, .9, .95, .99, .995, .999, 1.)
SUPPORT = 90.


def index(split):
    rows = json.loads((HERE.parent/'rgb_alias_option'/(split+'_records.json')).read_bytes())
    lookup = defaultdict(dict)
    for r in rows:
        lookup[r['i'],r['g'],r['c']][r['path']] = (r['time'], r['ok'] and r['source'] and r['obs']==r['c'])
    return lookup


def channel(wing, d, kind):
    if kind=='flagged':
        return [('empty',1-d),(str(wing),d)]
    return [(str(wing),(1+d)/2),(str(1-wing),(1-d)/2)]


def integrate(worlds, planner, kind, delta):
    time = good = 0.
    for (_,wing,_),paths in worlds.items():
        for signal, mass in channel(wing, delta, kind):
            if mass==0.:
                continue
            action=planner[signal][wing]
            seconds, valid = paths[action]
            time += mass*seconds
            good += mass*valid
    time /= len(worlds)
    good /= len(worlds)
    return {'elapsed':time, 'supported_fraction':good, 'priced':time+SUPPORT*(1.-good)}


def fit_plan(fit, menu, d, kind, require_source=False):
    signals=['empty','0','1'] if kind=='flagged' else ['0','1']
    plan={}
    for s in signals:
        costs = []
        for left,right in menu:
            total=0.
            for (_,wing,_),paths in fit.items():
                t,good=paths[(left,right)[wing]]
                mass = dict(channel(wing,d,kind)).get(s,0.)
                if require_source and mass > 0 and not good:
                    total = float("inf")
                    break
                total += mass*(t+SUPPORT*(not good))
            costs.append(total)
        plan[s] = menu[int(np.argmin(np.round(costs,10)))]
    return plan


def risk(a):
    t,valid=a
    return t+(0 if valid else SUPPORT)


def fplanes(test):
    output = []
    for i in range(60):
        cash = defaultdict(float)
        for c in range(2):
            full=[test[i,g,c] for g in range(2)]
            cash['known']+=sum(min(map(risk,w.values())) for w in full)/4
            cash['common']+=min(sum(risk(w[a]) for w in full)/4 for a in ACTIONS)
            for g,paths in enumerate(full):
                for name, action in [('masked','descend'),('side',('s_wait','s_descend')[g]),
                                     ('revealed',('s_wait','descend')[g])]:
                    cash[name]+=risk(paths[action])/4
        output.append([cash[k] for k in ['masked','side','revealed','common','known']])
    return np.array(output)


def sample_endpoints(cost):
    rng = np.random.default_rng(117451)
    bs = np.concatenate([rng.choice(np.arange(h,60,3),size=(20000,20),replace=True) for h in range(3)],axis=1)
    masked,side,revealed,common,oracle = cost[bs].mean(axis=1).T
    def quantiles(x):
        return np.quantile(x,[.025,.975]).tolist()
    linear = (masked-side)/(masked-revealed)
    return {
      'resampling':'20,000 percentile draws of complete layouts within each of three height strata; exploratory; trained rules fixed',
      'fully_revealed_masked_minus_original_side_95':quantiles(revealed-side),
      'flagged_linear_intersection_extended_past_one_95':quantiles(linear),
      'bootstrap_draws_intersection_past_one':int((linear>1.+1e-12).sum()),
      'fraction_is_not_posterior_probability':True,
      'oracle_uniform_cap_intersection_95':quantiles((common-side)/(common-oracle))
    }


def main():
    fit,test=index('fit'),index('test')
    result=json.loads((HERE/'results.json').read_bytes())
    core=result['jobs']['signed_cargo1_0.5']['priors']['0.5']
    menus={'six_masked':[(a,a) for a in ACTIONS], 'three_direct':[(a,a) for a in ACTIONS[:3]],
           'side_enabled':[(a,a) for a in ACTIONS[:3]]+list(product(ACTIONS[3:],repeat=2))}
    num=0
    curve={}
    for kind in ['flagged','symmetric']:
        curve[kind]=[]
        for d,row in zip(DELTAS,core[kind]['curve']):
            outcomes={}
            for name, actions in menus.items():
                plan=fit_plan(fit,actions,d,kind)
                outcomes[name]=integrate(test,plan,kind,d)
                assert abs(outcomes[name]['priced']-row[name])<1e-8
                num+=1
            strict = fit_plan(fit, menus['six_masked'], d, kind, require_source=True)
            outcomes['six_masked_enforce_all_eligible'] = integrate(test,strict,kind,d)
            assert abs(outcomes['six_masked_enforce_all_eligible']['supported_fraction']-1.) < 1e-9
            curve[kind].append({'delta':d,**outcomes})
    for worlds in [fit,test]:
        for (i,g,c),r in worlds.items():
            for a in ['descend','s_descend']:
                assert r[a] == worlds[i,1-g,c][a]
    costs=fplanes(test)
    masked,side,revealed,common,known=costs.mean(axis=0)
    assert abs(common-core['paired_oracle']['six']['best_common'])<1e-9
    assert abs(known-core['paired_oracle']['six']['perfect_gate'])<1e-9
    inferred=(masked-side)/(masked-revealed)
    assert abs(inferred-core['flagged']['crossovers']['six_masked_versus_original_side']['infimum'])<1e-8
    j={'source_result_sha256':hashlib.sha256((HERE/'results.json').read_bytes()).hexdigest(),
       'independent_integrated_cost_checks':num,'flagged_linear_crossover':inferred,
       'sensitivity_to_resampling':sample_endpoints(costs),'actual_seconds_and_valid_receipts':curve}
    (HERE/'audit.json').write_text(json.dumps(j,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    main()
