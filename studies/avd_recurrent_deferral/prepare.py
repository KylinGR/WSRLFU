"""Extract original training observations required by the three named target assignments."""
import argparse,ast,csv,hashlib,json,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np

def assignments(repo):
    tree=ast.parse((repo/'config.py').read_text())
    ns=ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id',None)=='instance_names'))
    groups=defaultdict(list)
    with (repo/'test_setups'/'training_set').open() as f:
        for s,n,k in csv.reader(f):
            if ns[n] in (2,5,25):groups[s,ns[n]].append(k)
    assert sum(map(len,groups.values()))==75
    return groups

def prepare(source,repo,archive,work):
    work.mkdir(parents=True,exist_ok=True);dest=work/'data';dest.mkdir(exist_ok=True);names=set();jobs={}
    for (s,obj),ori in sorted(assignments(repo).items()):
        rows=json.loads((source/'source_members'/(s+'.json')).read_bytes());ids=sorted(set(rows)-set(ori))
        extra=[ids[i] for i in np.linspace(0,len(ids)-1,min(20,len(ids)),dtype=int)]
        jobs[s+'/'+str(obj)]=[[k,'author'] for k in ori]+[[k,'added'] for k in extra]
        base='ActiveVisionDataset/'+s+'/'
        names.add(base+'annotations_new.json')
        for fr,node in rows.items():
            names.add(base+'bottleneck/'+fr[:-4]+'.npy')
            p=node.get('faster_rcnn_proposals')
            if p and p[2][obj-1]>0:
                name=fr[:-4]+'_'+''.join(str(int(p[j][obj-1])) for j in (4,5,6,7))+'.npy'
                names.add(base+'cropped_object_proposals_faster_rcnn_bottlenecks/0/'+name)
    h=sorted({s.split('/')[0].rsplit('_',1)[0] for s in jobs});assert len(h)==12 and not set(h)&{'Home_010','Home_015'}
    (work/'train_jobs.json').write_text(json.dumps(jobs,sort_keys=True)+'\n');file=work/'needed.txt';file.write_text('\n'.join(sorted(names))+'\n')
    print('training jobs',sum(map(len,jobs.values())),'groups',len(jobs),'files',len(names),flush=True)
    subprocess.run(['tar','-xzf',str(archive.resolve()),'-C',str(dest),'-T',str(file.resolve()),'--no-same-owner','--no-same-permissions'],check=True)
    assert all((dest/n).is_file() for n in names)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','repo','archive','work'):p.add_argument(k,type=Path)
    a=p.parse_args();prepare(a.source,a.repo,a.archive,a.work)
