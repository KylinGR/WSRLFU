"""Calculate the policy costs, physical time, service and purchased-view counts from registered branch summaries."""
from collections import Counter
from pathlib import Path
from itertools import product
import json
import numpy as np
from scipy.stats import beta
H=Path(__file__).resolve().parent
def read(name):return json.loads((H/name).read_bytes())
def main():
    p=read('policy.json')['policies'];records=read('test_observed_branches.json');ref=read('results.json')
    size=ref['layouts'];assert len(records)==size*4
    methods={};loss={};support={}
    rng=np.random.default_rng(1892100001)
    ix=np.concatenate([rng.choice(np.arange(k,size,3),(30000,size//3)) for k in range(3)],axis=1)
    def interval(d):return [float(d.mean()),*np.quantile(d[ix].mean(axis=1),(.025,.975)).tolist()]
    for name,model in p.items():
        clock=Counter();elapsed=np.zeros(size);sign=np.zeros((size,2,2),bool)
        for t in records:
            layout,g,c=t['i'],t['wing'],t['cargo'];b=t['branches'];f=b['pass']['front']
            plan=model['front'].get(str(f),{});first=plan.get('first','pass');side=-2
            if first=='side':
                side=b['s_pass']['side'];tag='s_'+plan.get('next',{}).get(str(side),'pass')
            else:tag=first
            r=b[tag];o=r['obs'];decl=-1
            if r['ok']:
                if 'external' in model:decl=model['external'].get(f'{f}/{tag}/{side}/{o}',-1)
                else:decl=model['validator'].get(str(o),-1)
            state=('failure' if not r['ok'] else 'unknown' if decl<0 else 'wrong' if decl!=c else 'supported' if decl==o==r['witness'] else 'true_unsupported')
            fee={'failure':90,'unknown':90,'wrong':180,'supported':0,'true_unsupported':180}[state]
            elapsed[layout]+=(r['seconds']+fee)/4;sign[layout,g,c]=state=='supported'
            clock[state]+=1;clock['purchased_photos']+=r['views'];clock['purchased_item_views']+=r['item_views']
            clock['side_purchase_intentions']+=first=='side';clock['actual_side_photos']+=int(first=='side' and r['side']>=0)
            clock['whole_seconds']+=r['whole_seconds'];clock['postdecision_seconds']+=r['seconds'];clock['path_'+tag]+=1
        result={'mean_loss':float(elapsed.mean()),'mean_supported':float(sign.reshape(size,4).mean(axis=1).mean()),'counts':dict(clock),'mean_original_elapsed':clock['whole_seconds']/(4*size),'mean_postdecision':clock['postdecision_seconds']/(4*size)}
        assert result==ref['methods'][name],name
        loss[name]=elapsed;support[name]=sign
    base=loss['logged_576_dp'];full=loss['full_576_dp']
    for name,v in loss.items():assert interval(v-base)==ref['versus_logged'][name]
    d=(support['full_576_dp'].mean(axis=(1,2))-support['logged_576_dp'].mean(axis=(1,2)))
    anyloss=int((support['full_576_dp']&~support['logged_576_dp']).any(axis=(1,2)).sum())
    blind=interval(loss['logged_576_blind']-base);delta=interval(base-full)
    formal={'logged_minus_full_loss':delta,'blind_minus_logged_loss':blind,'support_fraction_full_minus_logged':interval(d),'net_loss_layouts':int((d>0).sum()),'any_lost_support_layouts':anyloss,'any_lost_layout_upper975':float(beta.ppf(.975,1+anyloss,size-anyloss)) if anyloss<size else 1.,'joint_pass':bool(delta[2]<2 and blind[1]>0)}
    assert formal==ref['formal'];print(f'{len(records)} paired worlds and {len(p)} policies: all service, time, view, loss and interval values agree.')
if __name__=='__main__':main()
