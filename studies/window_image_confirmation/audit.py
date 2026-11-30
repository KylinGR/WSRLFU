"""Check native RGB and motion in every replication cell without using score.py."""
from pathlib import Path
from collections import Counter
from itertools import product
import hashlib,json,sys
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'window_belief_search'))
from native_audit import measure,report,motions
def main():
    assert (HERE/'complete.json').exists()
    checks=Counter();violations=[];cached={};nmiss=0
    def check(name,ok,case):
        checks[name+'_n']+=1;checks[name+'_ok']+=int(ok)
        if not ok and len(violations)<40:violations.append([name,str(case.relative_to(HERE)) if isinstance(case,Path) else str(case)])
    for i,l in product(range(480),(8,31)):
        cases={}
        for t,a in product((0,1),('pass','wait','descend','s_pass','s_wait','s_descend')):
            p=HERE/'raw'/f'{i:03d}'/f'{l}_{t}'/a;row=json.loads((p/'episode.json').read_bytes());c=row['config']
            check('sealed_registry',c['seed']==1511700001+i and c['i']==i and c['lead']==l and c['cargo']==t and row['executor']==a,p)
            check('mission_finished',row['completed'],p);q={r['kind']:r for r in row['receipts']};cases[(t,a)]=(q,motions(p),row)
            with np.load(p/'motion.npz') as z:
                tr=z['track'];check('loaded_elevator',bool(np.any((tr[:,15]>.4)&(tr[:,15]<c['height']-.4)&(tr[:,19]>=1)&(tr[:,20]>0))),p)
            for role,v in q.items():
                if not v['turned']:nmiss+=1;continue
                image=np.array(Image.open(p/(role+'.png')));key=hashlib.sha256(image.tobytes()).hexdigest()
                check('native_rgb',key==v['raw_sha'],p)
                if key not in cached:cached[key]=measure(image)
                check('image_readout',v['f']==cached[key],p)
                if role in ('initial','front','side'):
                    x,y,z=v['camera_xyz'];x+=1.08
                    bounds=(-.6<=x<=.75 and y<=.8 and 0<=z<=1.20) if role=='initial' else (x>=.74 and y<2.975 and z>=0)
                    check('parked_hidden_early',v['time']<row['decision']+l and sum(v['source_pixels'][:2])==0 and abs(v['rail']-1.68)<.1 and bounds,p)
                if role=='cargo' and report(v['f'])>=0:
                    check('emitted_symbol_source',report(v['f'])==t and v['source_pixels'][t]>=20 and abs(v['rail'])<.1,p)
        for a in ('pass','wait','descend','s_pass','s_wait','s_descend'):
            v0,m0,r0=cases[0,a];v1,m1,r1=cases[1,a]
            for k in ('initial','front','side') if a.startswith('s_') else ('initial','front'):
                have0=k in v0 and v0[k]['turned'];have1=k in v1 and v1[k]['turned']
                checks['both_absent_'+k]+=int(not have0 and not have1)
                checks['asymmetric_purchase_'+k]+=int(bool(have0)!=bool(have1))
                checks['class_digest_mismatch_both_present_'+k]+=int(have0 and have1 and v0[k]['raw_sha']!=v1[k]['raw_sha'])
                check('paired_'+k,have0 and have1 and v0[k]['raw_sha']==v1[k]['raw_sha'],(i,l,a))
            check('paired_motion',m0==m1 and r0['events']==r1['events'] and r0['time']==r1['time'],(i,l,a))
        for t in (0,1):
            q=[cases[t,a][0] for a in ('pass','wait','descend','s_pass','s_wait','s_descend')]
            check('six_path_prefix',len({(v['initial']['raw_sha'],v['front']['raw_sha']) for v in q if 'front' in v})==1,(i,l,t))
            check('three_side_prefix',len({v['side']['raw_sha'] for v in q[3:] if 'side' in v})==1,(i,l,t))
    obj={'checks':dict(checks),'first_discrepancies':violations,'failed_turns':nmiss,'distinct_photographs':len(cached)}
    (HERE/'audit.json').write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n');print(json.dumps(obj))
if __name__=='__main__':main()
