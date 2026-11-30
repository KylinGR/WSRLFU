"""Audit all new held-out source visits with the published Apple utility; retain individual failures."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,hashlib,json,os,sys
import numpy as np
from acquire import HERE,PREV,source
from lock_experiment import verify
sys.path.insert(0,str(PREV));from reference_audit import evaluate
def run(official):
    verify();feature=Path(os.environ.get('LEARNED_VIEW_FEATURES','/tmp/semantic-learned-view-features'))
    group=json.loads((HERE/'registry.json').read_text())['test']
    sums=Counter();errors=Counter();members=0;fail=[]
    with TemporaryDirectory() as tmp:
        root=Path(tmp);reg=root/'audit-tmp.json'
        for visit in group:
            v=visit['video_id']
            try:
                with np.load(feature/(v+'.npz')) as arr:
                    rows=[]
                    for t in range(3):
                        s={};b={}
                        for j,k in enumerate(('chair','sofa','toilet')):
                            s[k]=float(arr['target'][t,j,0]);box=arr['box'][t,j];b[k]=box.tolist() if np.isfinite(box).all() else None
                        rows.append(dict(score=s,box=b))
                (root/(v+'.vision.json')).write_text(json.dumps(rows))
                (root/(v+'.reference.json')).symlink_to((feature/(v+'.reference.json')).resolve())
                reg.write_text(json.dumps({'test':[visit]}))
                cli=argparse.Namespace(official=official,registry=reg,cache=source.CACHE,outputs=root,split='test')
                a=evaluate(cli);sums.update(a['counts']);members+=a['source_hashes_checked']['member_digests']
                for k,x in a['max_error'].items():errors[k]=max(errors[k],x)
            except Exception as err:
                fail.append({'visit':visit['visit_id'],'type':type(err).__name__,'detail':str(err)})
    return dict(registered_visits=len(group),verified=len(group)-len(fail),failed=fail,source_members=members,counts=dict(sums),max_error=dict(errors))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--official',type=Path,required=True);out=run(p.parse_args().official);print(json.dumps(out,indent=2,sort_keys=True))
