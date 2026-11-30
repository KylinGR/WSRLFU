"""Independent replay using decoded ray endpoints and ordered three-valued floor statuses."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'priority_patrol'
sys.path.insert(0,str(OLD))
from independent import decode,demand_answer

def check():
    output=json.loads((HERE/'results.json').read_text())
    table=json.loads((HERE/'study_decisions.json').read_text())
    files=sorted((HERE/'test_raw').glob('*.json'))
    assert len(files)==320
    cells=np.zeros((2,2,5))
    costs=np.zeros((len(files),2,2,2))
    learned=np.zeros((len(files),3))
    stats=Counter()
    raw_checksums={}
    for i,path in enumerate(files):
        ep=json.loads(path.read_bytes())
        world=ep['config']['world'];height=ep['config']['height']
        assert ep['config']['seed']==1277900001+i
        ex=np.array([bool((world>>(2*f))&3) for f in range(3)])
        arr=path.with_suffix('.npz')
        for x in (path,arr):
            raw_checksums[x.name]=sha256(x.read_bytes()).hexdigest()
        with np.load(arr) as motions:
            assert len(motions.files)==6
            for ir,d in enumerate(('up','down')):
                orig=1 if d=='up' else 3
                early,wait,back=[ep['rows'][d+'_'+a] for a in ('early','pass','return')]
                pub=[next(j for j,e in enumerate(x['events']) if e['event']=='dispatch') for x in (wait,back)]
                assert wait['events'][:pub[0]+1]==back['events'][:pub[1]+1]
                event=wait['events'][pub[0]]
                sl=[]
                for tag in ('pass','return'):
                    t=motions[d+'_'+tag];sl.append(t[t[:,0]<=event['time']+1e-6])
                assert len(sl[0]) and np.array_equal(*sl)
                stats['identical_native_prefixes']+=1
                state=[decode(r,world,stats) for r in (early,wait,back)]
                for j,order in enumerate(((1,2,3),(3,2,1))):
                    truth=demand_answer(ex,order)
                    use=event['ok'] and demand_answer(state[1],order) is None
                    row=back if use else wait;st=state[2] if use else state[1]
                    val=demand_answer(st,order)
                    good=row['service'] and val==truth
                    blank=not any(y in (0,1) for acq in row['receipts'] if acq['floor']==orig for y in acq['bits'])
                    cells[ir,j]+=[event['ok'],use,good and blank,good,row['service']]
                    def bill(record,received):
                        return record['seconds']+120*int(not record['service'] or not received)
                    costs[i,ir,j]=[.75*bill(wait,True)+.25*bill(row,val==truth),
                                   .75*bill(early,True)+.25*bill(early,demand_answer(state[0],order)==truth)]
                    label=('lowest','highest')[j]
                    for k,m in enumerate((table['height_route_order'][f'{d}/{label}/{height:.1f}'],
                                          table['height_route_shared'][f'{d}/shared/{height:.1f}'],int(ir==j))):
                        learned[i,k]+=costs[i,ir,j,m]/4
    err=[]
    D=costs[:,:,:,1].mean(0)-costs[:,:,:,0].mean(0)
    mu=[D[0,1]-D[0,0],D[1,0]-D[1,1]]
    mu.append(sum(mu))
    for r in range(2):mu.append((cells[r,r,1]-cells[r,1-r,1])/cells[r,r,0])
    for r in range(2):mu.append((cells[r,1-r,2]-cells[r,r,2])/len(files))
    for x,y in zip(mu,output['primary']['estimates'].values()):
        err.append(abs(x-y['point']))
    for r,d in enumerate(('up','down')):
        for j,o in enumerate(('lowest','highest')):
            c=output['cells'][d+'/'+o]
            assert list(cells[r,j])==[c[k] for k in ('dispatch','return_chosen','correct_supported_service_origin_unknown',
                                                        'correct_supported_service','physical_finish')]
    for x,k in zip(learned.mean(0),('adaptive','shared','nominal')):
        err.append(abs(x-output['method_bills'][k]))
    assert max(err)<1e-9
    return {'primary_and_method_max_discrepancy':max(err),'stats':dict(stats),'datasets':len(files),'sha256':raw_checksums}

if __name__=='__main__':
    record=check()
    (HERE/'audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record['primary_and_method_max_discrepancy'],record['stats'])
