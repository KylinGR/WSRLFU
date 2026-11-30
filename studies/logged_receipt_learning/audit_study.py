"""Independent audit of one-shot logging, bought-source-only labels and matched physical execution."""
from pathlib import Path
from collections import Counter
from itertools import product
import hashlib,json,sys
import numpy as np
from PIL import Image
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'window_belief_search'))
from native_audit import measure,report,visibility,motions
T=('pass','wait','descend','s_pass','s_wait','s_descend')
def read(p):return json.loads(p.read_bytes())
def main():
    assert (H/'test_complete.json').exists();reg=read(H/'registry.json');stats=Counter();missing=Counter();memo={};mismatches=[]
    def ck(name,condition,ctx):
        stats[name+'_n']+=1;stats[name+'_ok']+=int(condition)
        if not condition and len(mismatches)<40:mismatches.append([name,str(ctx.relative_to(H)) if isinstance(ctx,Path) else str(ctx)])
    for arm in ('logged','full','test'):
        training=arm!='test'
        fields=read(H/(arm+'_observations.json')) if training else []
        j=0
        for row in reg[arm]:
            i=row['index'];worlds=list(product((0,1),repeat=2)) if arm=='test' else [(row['shutter'],row['cargo'])]
            inputs={}
            for gate,cargo in worlds:
                ds=H/'raw'/arm/f'{i:03d}'/('assigned' if training else f'{gate}_{cargo}');paths=sorted(ds.glob('*/episode.json'))
                ck(arm+'_rig_count',len(paths)==(1 if arm=='logged' else 6 if arm=='full' else 7),ds)
                acts={}
                for p in paths:
                    z=read(p);q={v['kind']:v for v in z['receipts']};name=z['executor'];conf=z['config'];ck('native_config_matches_prespecified',conf['seed']==row['seed'] and conf['cargo']==cargo and conf['shutter']==gate,p)
                    inputs[gate,cargo,name]=q
                    for k,v in q.items():
                        if not v['turned']:missing[arm+'_failed_turn']+=1;continue
                        pixels=np.asarray(Image.open(p.parent/(k+'.png')));sh=hashlib.sha256(pixels.tobytes()).hexdigest()
                        ck('all_purchased_rgbs',sh==v['raw_sha'],p)
                        if sh not in memo:memo[sh]=measure(pixels)
                        ck('independent_sensor',memo[sh]==v['f'],p)
                        if k in ('initial','front','side'):
                            ck('pre_item',v['time']<z['decision']+31. and sum(v['source_pixels'][:2])==0,p)
                    acts[name]=(z,q,motions(p.parent))
                    if training:
                        dsrow=fields[j];j+=1;ck('training_no_undisclosed_fields',set(dsrow)=={'path','front','side','obs','witness','ok','p_root','p_second','seconds','whole_seconds','views','item_views'},p)
                        terminal=q.get('cargo');op=terminal is not None and terminal['turned']
                        compatible=[s for s in (0,1) if op and abs(terminal['rail'])<.1 and terminal['source_pixels'][s]>=20]
                        wit=compatible[0] if len(compatible)==1 else -1
                        ck('training_bought_witness',dsrow['witness']==wit and dsrow['obs']==(report(terminal['f']) if op else -1) and dsrow['item_views']==int(bool(op)),p)
                        ck('training_bought_count',dsrow['views']==sum(v['turned'] for v in q.values()),p)
                        cfg=z['config']
                        if arm=='logged':
                            root=z['call_log'][0];u=row['root_draw'];a=('pass' if u<1/6 else 'wait' if u<2/6 else 'descend' if u<.5 else 'side')
                            ck('randomized_actual_root',root['a']==a and abs(root['p']-(.5 if a=='side' else 1/6))<1e-10,p)
                            sc=next((v for v in z['call_log'] if v['stage']=='side'),None)
                            if sc:
                                s=q.get('side');symbol=visibility(s['f']) if s and s['turned'] else -1;vals=(.2,.55,.25) if symbol==1 else (.2,.25,.55)
                                x=row['side_draw'];ai=0 if x<vals[0] else 1 if x<sum(vals[:2]) else 2
                                ck('randomized_actual_continuation',sc['a']==T[ai] and abs(sc['p']-vals[ai])<1e-10 and sc['bit']==symbol,p)
                if not training:
                    online,ov,otr=acts['online'];branch=('s_' if online['first']=='side' else '')+online['continuation']
                    if branch not in acts:branch='s_pass'
                    scripted,sv,strack=acts[branch];ck('test_live_exact_motion',otr==strack,ds);ck('test_live_exact_views',ov==sv and online['events']==scripted['events'] and online['time']==scripted['time'],ds)
            if not training:
                # Early item-indistinguishability checked only on actual four-way acquired views.
                for role in ('initial','front'):
                    photos=[inputs[g,c,'pass'].get(role) for g,c in worlds]
                    if all(v and v['turned'] for v in photos):
                        ck('four_class_and_shutter_equal_'+role,len({v['raw_sha'] for v in photos})==1,i)
                    else:missing['four_way_missing_'+role]+=1
        if training:ck('projection_arm_length',j==len(fields),arm)
    out=dict(checks=dict(stats),missing=dict(missing),unique_arrays=len(memo),first_issues=mismatches)
    (H/'native_audit.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
