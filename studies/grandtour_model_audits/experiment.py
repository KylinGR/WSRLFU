from collections import Counter,defaultdict
from itertools import product
import argparse,json,math,time
from pathlib import Path
import numpy as np
from model import Problem,selector
from source import H,O,FIT_IDS,Source,metadata,dump,sha
METHODS=('full','separate_adaptive','shared_adaptive','separate_ordered','shared_ordered','midpoint','fixed')
class Engine:
    def __init__(self,rows,method,source,verify=False):
        self.rows=rows;self.method=method;self.source=source;self.cache={};self.problems={};self.seen={};self.generic={} if verify else None;self.solver_time=0.
    def decide(self,age,speed,stage=None):
        k=(age,speed,stage)
        if k in self.seen:return self.seen[k],[]
        p=self.problems.setdefault(k,Problem(selector(self.rows,age,speed),stage))
        def check(problem,low,remaining,roots):
            state=(k,tuple(low.tolist()),tuple(remaining.tolist()))
            if state not in self.generic:
                start=time.perf_counter();v=problem.verify_generic(low,remaining,roots);self.solver_time+=time.perf_counter()-start;self.generic[state]=v
        act,reads=p.choose(self.cache,self.source.get,self.method,check if self.generic is not None else None);self.seen[k]=act
        return act,reads
def fit_material(path):
    rows,miss=metadata(path,FIT_IDS);assert not miss and len(rows)==400
    keys=[k for row in rows for k in row['keys'] if k is not None]
    assert len(keys)==len(set(keys))==352
    npairs={(k.split('/')[0],z) for k in keys for z in k.split('/')[1:]};assert len(npairs)==2*len(keys)
    dump(H/'calibration_index.json',rows)
    dump(H/'source_layout.json',dict(training_jobs=len(rows),past_coordinate_pairs=len(keys),distinct_raw_timepoints=len(npairs),
               known_missions=list(FIT_IDS),block_sizes={m:(path/'decoded'/m/'prism_position/point/0.0').stat().st_size for m in FIT_IDS}))
def replay(root,rows,test,mode):
    # Each engine receives only age/speed, then the one purchased lock symbol if its root authorizes a preview.
    def run_once(engine,r):
        first,a=engine.decide(r['age'],r['speed'])
        if first=='preview':final,b=engine.decide(r['age'],r['speed'],r['status'])
        else:final=first;b=[]
        return first,final,a,b
    cold={};stats=defaultdict(Counter);persistent=Engine(rows,mode,Source(root,FIT_IDS),verify=(mode=='shared_adaptive'));fresh_mission={};transcripts=[];first_case=None;source=Source(root,{x['m'] for x in test})
    for r in test:
        m=r['m'];age=r['age'];speed=r['speed'];pub=(age,speed)
        # For repeat tickets memoize results of an identical COLD computation, preserving staged information flow.
        if pub not in cold:
            base=Engine(rows,mode,Source(root,FIT_IDS));first,past=base.decide(age,speed);cells={}
            for stat in ((0,1) if first=='preview' else (None,)):
                again=Engine(rows,mode,Source(root,FIT_IDS));a,k1=again.decide(age,speed);assert a==first and k1==past
                b,k2=again.decide(age,speed,stat) if a=='preview' else (a,[])
                cells[stat]=(a,b,k1,k2,again.source.bytes,len(again.source.blocks))
            cold[pub]=(first,cells)
        first,cels=cold[pub];cf,ca,cr,cl,cb,cblocks=cels[r['status'] if first=='preview' else None]
        jf,ja,jr,jl=run_once(persistent,r)
        if m not in fresh_mission:fresh_mission[m]=Engine(rows,mode,Source(root,FIT_IDS))
        mf,ma,mr,ml=run_once(fresh_mission[m],r)
        assert (jf,ja)==(cf,ca)==(mf,ma)
        if first_case is None:first_case=dict(m=m,j=r['j'],root=jf,action=ja,root_keys=len(jr),all_keys=len(jr)+len(jl),raw_xyz_bytes=cb)
        entry=stats[m];entry['jobs']+=1;entry['cold_root']+=len(cr);entry['cold_all']+=len(cr)+len(cl);entry['cold_blocks_bytes']+=cb;entry['cold_raw_points']+=2*(len(cr)+len(cl));entry['cold_blocks']+=cblocks
        entry['shared_root']+=len(jr);entry['shared_all']+=len(jr)+len(jl);entry['mission_root']+=len(mr);entry['mission_all']+=len(mr)+len(ml)
        entry['preview']+=jf=='preview';entry['early']+=ja=='early';entry['late']+=ja=='late';entry['decline']+=ja=='none'
        key=r['keys'][0 if ja=='early' else 1] if ja!='none' else None
        y=source.get(key) if key is not None else -1
        cls=('unknown' if y<0 else 'positive' if y==1 else 'negative');entry[cls]+=1
        entry['utility_cents']+=100*(y==1)-int(jf=='preview')-{'early':10,'late':12,'none':0}[ja]
        transcripts.append([m,r['j'],jf,ja,y,len(cr),len(cr)+len(cl),len(jr),len(jr)+len(jl)])
    sums=Counter()
    for m,v in stats.items():
        v['mission_xyz_bytes']=fresh_mission[m].source.bytes;v['mission_xyz_blocks']=len(fresh_mission[m].source.blocks);sums.update(v)
    cp={str(k):{str(s):dict(root=a,terminal=b,root_keys=rx,post_keys=px,bytes=bs,blocks=bn) for s,(a,b,rx,px,bs,bn) in states.items()} for k,(r,states) in cold.items()}
    return dict(missions={m:dict(v) for m,v in stats.items()},totals=dict(sums),first_job=first_case,global_distinct_label_queries=len(persistent.cache),global_distinct_xyz_timepoints=2*len(persistent.cache),
       global_compressed_xyz_bytes=persistent.source.bytes,global_chunks=sorted(persistent.source.blocks),generic_states=len(persistent.generic or ()),generic_all_agree=all((persistent.generic or {}).values()),
       global_physical_label_calls=persistent.source.calls,reference_utility_equal_mission=float(np.mean([v['utility_cents']/100/v['jobs'] for v in stats.values()])),
       cold_queries_equal_mission=float(np.mean([v['cold_all']/v['jobs'] for v in stats.values()])),transcripts=transcripts,cold_model_receipts=cp)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('index','freeze','test'));p.add_argument('source',type=Path);a=p.parse_args()
    if a.mode=='index':fit_material(a.source);return
    if a.mode=='freeze':
        assert not (H/'lock.json').exists() and not (H/'results.json').exists() and not (H/'test_index.json').exists()
        from datetime import datetime,timezone
        dump(H/'lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha256={q.name:sha(q) for q in [H/n for n in ('PROTOCOL.md','source.py','model.py','experiment.py','calibration_index.json','source_layout.json')]}));return
    for name,dig in json.loads((H/'lock.json').read_bytes())['sha256'].items():assert sha(H/name)==dig,name
    rows=json.loads((H/'calibration_index.json').read_bytes());catalog=json.loads((O/'catalog.json').read_bytes());test,missing=metadata(a.source,[q['id'] for q in catalog if q['id'] not in FIT_IDS])
    assert len(test)==2904 and len({r['m'] for r in test})==37 and len(missing)==7
    dump(H/'test_index.json',test);out={}
    for method in METHODS:
        print('evaluating',method,flush=True);out[method]=replay(a.source,rows,test,method)
    report={};full=out['full']['transcripts'];methods={k:v for k,v in out.items() if k not in ('fixed','midpoint')}
    for name,v in out.items():
        report[name]=dict(matched_root=sum(x[2]==y[2] for x,y in zip(v['transcripts'],full)),matched_path=sum(x[2:4]==y[2:4] for x,y in zip(v['transcripts'],full)))
    rng=np.random.default_rng(189270001);ms=sorted(out['full']['missions']);ix=rng.integers(len(ms),size=(20000,len(ms)))
    def compare(l,r):
        vals=np.asarray([(out[l]['missions'][m]['cold_all']-out[r]['missions'][m]['cold_all'])/out[l]['missions'][m]['jobs'] for m in ms])
        return [float(vals.mean()),*np.quantile(vals[ix].mean(axis=1),(.025,.975)).tolist()]
    cs={k:compare(a,b) for k,a,b in [('ordered','separate_ordered','shared_ordered'),('adaptive','separate_adaptive','shared_adaptive'),('full','full','shared_adaptive')]}
    gate=all(report[k]['matched_path']==len(test) for k in methods) and out['shared_adaptive']['generic_all_agree'] and cs['ordered'][1]>0
    dump(H/'results.json',dict(methods=out,comparisons=cs,full_matches=report,gate=gate,missing=missing));print(cs,gate,flush=True)
if __name__=='__main__':main()
