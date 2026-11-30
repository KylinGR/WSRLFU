from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json,hashlib,sys
from collections import Counter
import numpy as np
from PIL import Image
from sensor import outcome,PROFILES
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'rgb_alias_patrol';DIRECT=HERE.parent/'rgb_alias_option'
PATHS=('pass','wait','descend','s_pass','s_wait','s_descend')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,j):p.write_text(json.dumps(j,sort_keys=True,indent=2)+'\n')
def layout(job):
    phase,i=job;res=[];cache={}
    for g,c,p in product((0,1),(0,1),PATHS):
        path=(OLD/(phase+'_fixed_optics') if p.startswith('s_') else DIRECT/(phase+'_direct'))/f'{i:03}_{g}_{c}'/p
        e=json.loads((path/'episode.json').read_bytes());caps={r['kind']:r for r in e['receipts']};cap=caps.get('cargo')
        eligible=bool(cap and cap['turned'] and cap['source_pixels'][c]>=20 and abs(cap['rail'])<.1)
        ok=bool(e['completed'] and e['core']==0 and caps['initial']['turned'] and caps['initial']['source_pixels'][2]>=20 and abs(caps['initial']['rail']-1.68)<.1)
        if cap and cap['turned']:
            im=np.asarray(Image.open(path/'cargo.png').convert('RGB'))
            sha=hashlib.sha256(im.tobytes()).hexdigest();assert sha==cap['raw_sha']
            if sha not in cache:
                cache[sha]=[outcome(im,profile) for profile in PROFILES.values()]
            y=cache[sha]
        else:sha=None;y=[-1]*len(PROFILES)
        assert y[0]==e['declared']
        res.append(dict(i=i,g=g,c=c,p=p,eligible=eligible,ok=ok,obs=y,seconds=e['time']-e['decision'],raw_sha=sha))
    return res
def main():
    split=sys.argv[1];assert split in ('fit','test')
    lockname='sensor_lock' if split=='fit' else 'assessment_lock'
    lock=json.loads((HERE/(lockname+'.json')).read_text())
    for name,sha in lock['files'].items():assert digest(HERE/name)==sha,name
    n={'fit':18,'test':60}[split]
    with ProcessPoolExecutor(max_workers=6) as ex:
        all_rows=list(ex.map(layout,((split,i) for i in range(n))))
    write(HERE/(split+'_observations.json'),{'profiles':list(PROFILES),'rows':[r for chunk in all_rows for r in chunk]})
if __name__=='__main__':main()
