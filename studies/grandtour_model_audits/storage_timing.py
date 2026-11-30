"""Secondary runtime check: a real vectorized eager XYZ reader versus a persistent lazy certificate, with the same warm filesystem."""
import argparse,json,time
from itertools import cycle
from pathlib import Path
import numpy as np,zarr
from source import H,FIT_IDS,Source,dump
from experiment import Engine
class Vector:
    def __init__(self,raw,rows):
        self.labels={};self.bytecount=0;self.blocks=0
        for m in FIT_IDS:
            keys=sorted({k for t in rows for k in t['keys'] if k is not None and k.startswith(m+'/')})
            if not keys:continue
            base=raw/'decoded'/m/'prism_position/point';coords=zarr.open_array(str(base),mode='r')[:];ids=np.asarray([list(map(int,k.split('/')[1:])) for k in keys])
            dist=np.linalg.norm(coords[ids[:,0]]-coords[ids[:,1]],axis=1);self.labels.update(zip(keys,np.where(np.isfinite(dist),(dist>=.3).astype(int),-1).tolist()))
            self.bytecount+=sum(p.stat().st_size for p in base.glob('[0-9]*'));self.blocks+=sum(1 for p in base.glob('[0-9]*'))
    def get(self,key):return self.labels[key]
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);a=p.parse_args();rows=json.loads((H/'calibration_index.json').read_bytes());jobs=json.loads((H/'test_index.json').read_bytes());ref=json.loads((H/'results.json').read_bytes())['methods']['full']['transcripts']
    methods=('vector_eager','full','separate_adaptive','shared_adaptive','midpoint');times={k:[] for k in methods};out={}
    # Fixed rotated order, retaining the first timed run; per-method OS page cache is not forcibly purged.
    for turn in range(5):
        for name in methods[turn:]+methods[:turn]:
            t=time.perf_counter();cpu=time.process_time();src=Vector(a.raw,rows) if name=='vector_eager' else Source(a.raw,FIT_IDS)
            e=Engine(rows,'full' if name=='vector_eager' else name,src)
            for r,z in zip(jobs,ref):
                b,_=e.decide(r['age'],r['speed']);f=e.decide(r['age'],r['speed'],r['status'])[0] if b=='preview' else b
                assert (b,f)==(z[2],z[3])
            times[name].append([time.perf_counter()-t,time.process_time()-cpu]);out[name]={'all_actions_match':True,'raw_bytes':src.bytecount if name=='vector_eager' else src.bytes,'opened_chunks':src.blocks if name=='vector_eager' else len(src.blocks),'point_pairs_evaluated':len(src.labels) if name=='vector_eager' else src.calls}
    for k in methods:out[k].update(all_wall_cpu_seconds=times[k],median_wall_cpu_seconds=np.median(times[k],axis=0).tolist())
    dump(H/'storage_timing.json',dict(notes='local warmed page cache; one task-wide historical-label cache; preread timestamps and command metadata; no current-route execution or MILP benchmarking included',methods=out));print({k:round(v['median_wall_cpu_seconds'][0],4) for k,v in out.items()})
if __name__=='__main__':main()
