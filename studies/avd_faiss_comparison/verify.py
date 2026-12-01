"""Compare support and both forms of official FAISS ADC on every released legal test candidate."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import faiss
import numpy as np
from compare import load_data
from model import OpticModel,one,read
from timing import CASES


class NativeADC:
    """End-to-end faiss::IndexPQ top-one C++ search through the same operator interface."""
    def __init__(self,model,objids):
        self.model=model;self.keys=model.keys;self.indices={}
        for obj in objids:
            ix=faiss.clone_index(model.index)
            ix.add(model.data[obj]['Y'])
            # faiss's own encoded byte stream agrees with individual records used by the wire ledger.
            assert np.array_equal(faiss.vector_to_array(ix.codes),model.data[obj]['code'].ravel())
            self.indices[obj]=ix
    def read(self,feat,obj,certificate):
        assert not certificate
        distances,_=self.indices[obj].search(self.model.load(feat)[None,:],1)
        return np.clip(distances[0],-1,1)


def verify(work,pqwork,output):
    faiss.omp_set_num_threads(1)
    graph,jobs,cut=load_data(work)
    legal=[(p[2],int(obj),p[0]) for scene in graph.values() for node in scene.values() for obj,p in node['proposals'].items() if p and p[2]]
    objects=sorted({obj for _,obj,_ in legal})
    out={}
    for family,param in CASES[1:]:
        name=family+str(param)
        m=OpticModel(work,pqwork/f'index-{param}.faiss',family,param)
        native=NativeADC(m,objects) if family=='pq' else None
        comparisons=0;contained=0;min_margin=float('inf');adc_tier_disagree=0;adc_maxerr=0.;all_route_agreement={}
        for feat,obj,confidence in legal:
            full=m.native(feat,obj,tuple(range(len(m.keys[obj]))))
            lo,hi=m.read(feat,obj,True)
            assert np.all(lo<=hi)
            contained+=int(np.sum((lo<=full)&(full<=hi)))
            comparisons+=len(full);min_margin=min(min_margin,float(np.minimum(full-lo,hi-full).min()))
            if native is not None:
                direct=m.read(feat,obj,False)
                val,ids=native.indices[obj].search(m.load(feat)[None,:],len(full))
                by_id=np.empty(len(full));by_id[ids[0]]=val[0]
                adc_maxerr=max(adc_maxerr,float(np.abs(direct-np.clip(by_id,-1,1)).max()))
                for k in ('f1','p80','track'):
                    adc_tier_disagree+=int((.5*(confidence+max(by_id))>=cut[k])!=(.5*(confidence+max(direct))>=cut[k]))
        assert comparisons==contained,(family,param,comparisons-contained,min_margin)
        if native is not None:
            routes=json.loads(gzip.decompress((pqwork/f'actions-{name}.json.gz').read_bytes()))
            for boundary in ('f1','p80'):
                matching=0;memo={}
                for (_,job),ref in zip(jobs,routes[f'{boundary}/direct/cold']):
                    rr,_,_,_=one(native,graph,job,(cut[boundary],cut['track']),'direct',set(),memo)
                    matching+=rr==ref
                all_route_agreement[boundary]=matching
            # Future regressions of the explicit ADC comparator must not silently change downstream results.
            assert min(all_route_agreement.values())==len(jobs)
        out[name]=dict(source_candidate_rows=len(legal),candidate_gallery_comparisons=comparisons,
            contained=contained,minimum_observed_containment_slack=min_margin,
            faiss_native_scan_vs_explicit_adc_max_absolute_score_error=adc_maxerr if native else None,
            native_adc_tier_boundary_disagreements=adc_tier_disagree if native else None,
            native_vs_explicit_identical_downstream_routes=all_route_agreement)
        print(name,comparisons,min_margin,all_route_agreement,flush=True)
    raw=read(pqwork/'policy-full0.json')
    ref=json.loads(gzip.decompress((work/'sealed.json.gz').read_bytes()))
    evidence={};checked=0
    for family,param in CASES:
        name=family+str(param);r=read(pqwork/f'policy-{name}.json');log=(pqwork/f'actions-{name}.json.gz').read_bytes()
        assert hashlib.sha256(log).hexdigest()==r['actions_sha256']
        logs=json.loads(gzip.decompress(log))
        for arm,traces in logs.items():
            cutoff,mode,state=arm.split('/')
            if mode not in ('full','reopen'):continue
            target=ref[f'{cutoff}/0/full/cold']
            assert len(traces)==len(jobs) and all(e==t['events'] for e,t in zip(traces,target))
            checked+=len(traces)
        evidence[name]=r['actions_sha256']
    result=dict(encoder_space=2048,unique_legal_features=len({k for k,_,_ in legal}),
                comparisons=out,byte_verified_action_hashes=evidence,
                independently_checked_certified_and_full_routes=checked,
                original_reference_actions_sha256=hashlib.sha256((work/'sealed.json.gz').read_bytes()).hexdigest())
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('work','pqwork','output'):p.add_argument(name,type=Path)
    a=p.parse_args();verify(a.work,a.pqwork,a.output)
