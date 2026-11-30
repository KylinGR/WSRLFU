"""Prepare each training enrollment separately; only purchased-route evidence leaves the simulator vault."""
import json
from pathlib import Path
from design import H,N,save,verify
from receipt import observed,FIELDS
def main():
    verify('design_lock.json')
    for cohort in ('logged','full'):
        assert (H/(cohort+'_complete.json')).exists()
        out=[];counts=[]
        for i in range(N[cohort]):
            paths=sorted((H/'raw'/cohort/f'{i:03d}'/'assigned').glob('*/episode.json'));counts.append(len(paths))
            for p in paths:out.append(observed(json.loads(p.read_bytes())))
        assert all(k==(1 if cohort=='logged' else 6) for k in counts)
        assert len(out)==576 and all(set(x)==FIELDS for x in out)
        save(H/(cohort+'_observations.json'),out)
if __name__=='__main__':main()
