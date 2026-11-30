"""Audit acquired sensor sources and branch routing independently of fitted-policy scores."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
DIRECT=('pass','wait','descend')

def run_layout(item):
    folder,i=item;counter=Counter();pairs=defaultdict(dict);wrong=Counter()
    for p in sorted(folder.glob(f'{i:03d}_*/*/episode.json')):
        r=json.loads(p.read_bytes());c=r['config'];acts=tuple(r['assigned_path']);photo={}
        counter['assigned']+=1
        assert [a['action'] for a in r['decisions']]==list(acts)
        status=(c['shutter'],c['cargo'],c['late'])
        counter['mandatory_failures']+=not r['ok']
        rs={q['kind']:q for q in r['receipts']}
        for kind,q in rs.items():
            if not q['turned']:continue
            rgb=np.array(Image.open(p.parent/(kind+'.png')).convert('RGB'))
            sh=hashlib.sha256(rgb.tobytes()).hexdigest()
            assert sh==q['raw_sha']
            photo[kind]=sh;counter['actual_rgb']+=1
            if kind in ('initial','front','side'):
                counter['preterminal_with_cargo_pixels']+=sum(q['source_pixels'][:2])>0
                counter['preterminal_frames']+=1
        if 'cargo' in rs:
            v=rs['cargo'];ground=v['turned'] and v['source_pixels'][c['cargo']]>=20 and abs(v['rail'])<.10
            assert bool(ground)==r['source']
        else:assert not r['source']
        if r['beam']:
            x,y=r['beam'];assert len(r['beam'])==2 and 1.19<y['time']-x['time']<1.21
            b=bool(0<=x['distance']<1 and (y['distance']<0 or y['distance']-x['distance']>.48))
            assert b==r['probe']
            assert all(abs(np.linalg.norm(z['direction'])-1)<1.e-8 for z in r['beam'])
            counter['acquired_beam_pairs']+=1
            counter['initial_hit_gate']+=x['hit']==r['actual_gate']
            counter['probe_signal_matches_gate_mode']+=b==(not c['late'])
            counter['probe_signal_matches_actuation']+=b==(y['door']-x['door']>1.)
            if b!=(not c['late']):wrong[str(acts)]+=1
        pairs[(acts,status[0],status[2])][status[1]]=(photo.get('initial'),photo.get('front'),photo.get('side'),r['probe'])
    for a in pairs.values():
        assert set(a)=={0,1}
        counter['matched_cargo_pairs']+=1
        counter['preterminal_rgb_and_beams_invariant_to_cargo']+=a[0]==a[1]
    return counter,wrong

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    output={}
    for stage,n in [('fit',12),('test',30)]:
        c=Counter();w=Counter()
        with ProcessPoolExecutor(a.workers) as ex:
            for v,mm in ex.map(run_layout,[(HERE/(stage+'_native'),i) for i in range(n)]):c+=v;w+=mm
        assert c['assigned']==n*8*15 and c['matched_cargo_pairs']==n*4*15
        output[stage]={'counts':dict(c),'probe_mismatch_paths':dict(w)}
    (HERE/'source_audit.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    print(output)
