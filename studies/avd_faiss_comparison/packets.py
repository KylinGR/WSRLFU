"""Export actual ordered first-use traffic on exactly the 200 cold or shared timed jobs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import faiss
import numpy as np
from compare import load_data
from model import OpticModel,one,codec

class Recorder:
    def __init__(self,base,mode,state,blobs):
        self.base=base;self.mode=mode;self.keys=base.keys;self.state=state
        self.headers=set();self.originals=set();self.blobs=blobs
    def begin(self):
        if self.state=='cold':self.headers.clear();self.originals.clear()
        self.groups=[];self.query_no=-1
    def save(self,kind,feat,obj,indices):
        registry=self.keys[obj];seen=self.originals if kind=='full' else self.headers;gr=self.base.data[obj];records=[]
        for j in indices:
            key=registry[j]
            if key in seen:continue
            seen.add(key)
            y=gr['Y'][j]
            if kind=='full':raw=y.tobytes()
            elif self.base.family=='scalar':raw=codec.encode(y,self.base.param)[0]
            else:
                tail=np.stack((gr['N'][j],gr['R'][j]),axis=1).astype('<f8').tobytes()
                raw=gr['code'][j].tobytes()+tail
            wire=codec.wire(raw);assert len(wire)==self.base.sizes[key][kind!='full']
            sha=hashlib.sha256(wire).hexdigest()
            dest=self.blobs/sha
            if not dest.exists():dest.write_bytes(wire)
            records.append(dict(source_id=key,sha256=sha,bytes=len(wire)))
        if records:self.groups.append(dict(feature_bearing_acquisition=self.query_no,kind=kind,records=records))
    def read(self,feat,obj,cert):
        self.query_no+=1;self.save('header',feat,obj,range(len(self.keys[obj])))
        return self.base.read(feat,obj,cert)
    def native(self,feat,obj,indices):
        if self.mode=='full':self.query_no+=1
        self.save('full',feat,obj,indices)
        return self.base.native(feat,obj,indices)

def export(work,pqwork,dest):
    dest.mkdir(parents=True,exist_ok=True);blobs=dest/'blobs';blobs.mkdir(exist_ok=True)
    faiss.omp_set_num_threads(1);graph,jobs,cut=load_data(work)
    selected=list(range(100))+list(range(400,500))
    summary={}
    for family,param in [('full',0),('scalar',4),('scalar',8),('pq',64),('pq',2048)]:
        name=family+str(param);base=OpticModel(work,pqwork/f'index-{param}.faiss',family,param)
        mode='full' if family=='full' else 'reopen'
        refs=json.loads(gzip.decompress((pqwork/f'actions-{name}.json.gz').read_bytes()))[f'f1/{mode}/cold']
        for state in ('cold','shared'):
            recorder=Recorder(base,mode,state,blobs);rows=[];held=set()
            for idx in selected:
                cohort,job=jobs[idx];scene,_,obj,_=job;recorder.begin()
                if state=='cold':held.clear()
                trace,*_=one(recorder,graph,job,(cut['f1'],cut['track']),mode,held,memo=None)
                assert trace==refs[idx]
                eligible=[]
                for step,(frame,act,_) in enumerate(trace):
                    p=graph[scene][frame]['proposals'].get(str(obj))
                    if p and p[2]:eligible.append((step,frame))
                assert len(eligible)==recorder.query_no+1
                for r in recorder.groups:r['step'],r['frame']=eligible[r.pop('feature_bearing_acquisition')]
                rows.append(dict(catalog_index=idx,cohort=cohort,job=job,reads=recorder.groups,views=len(trace)))
            data=json.dumps(rows,separators=(',',':'),sort_keys=True).encode()
            (dest/f'{name}-{state}.json.gz').write_bytes(gzip.compress(data,mtime=0))
            groups=[grp for row in rows for grp in row['reads']]
            summary[name+'/'+state]=dict(jobs=len(rows),views=sum(row['views'] for row in rows),applications_messages=len(groups),
                records=sum(len(g['records']) for g in groups),wire_payload_bytes=sum(p['bytes'] for g in groups for p in g['records']),
                header_bytes=sum(p['bytes'] for g in groups if g['kind']=='header' for p in g['records']))
    (dest/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('work','pqwork','dest'):p.add_argument(n,type=Path)
    a=p.parse_args();export(a.work,a.pqwork,a.dest)
