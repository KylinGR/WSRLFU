"""Cross-check real framed transfers and routes against a second reconstruction of the memory requests."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import tempfile
import faiss
import numpy as np
from live import here
from compare import load_data
from model import OpticModel,one
from packets import Recorder

PROFILES=('loopback','8M_8ms','100M_8ms','100M_50ms')

def audit(work,pq,source_packets,results,output):
    faiss.omp_set_num_threads(1)
    actual=json.loads(results.read_bytes())
    client=actual['client_affinity']
    assert len(client)==1
    for mask in actual['server_affinity_by_profile'].values():
        assert len(mask)==1 and set(mask).isdisjoint(client)
    assert len({tuple(s) for s in actual['server_affinity_by_profile'].values()})==1
    assert actual['independent_server_start_method']=='spawn'
    assert tuple(sorted(actual['server_affinity_by_profile']))==tuple(sorted(PROFILES))
    ix=list(map(int,np.linspace(0,99,20,dtype=int)))+list(map(int,400+np.linspace(0,99,20,dtype=int)))
    assert actual['catalog_indices']==ix and len(set(ix))==40
    # The inherited thresholds omit the current training scan. Two training homes have sibling scans.
    graph,jobs,cut=load_data(work);expected={}
    # Use a fresh archive interface, independent of the TCP client, socket code or timing identities.
    refs=json.loads(gzip.decompress((pq/'actions-full0.json.gz').read_bytes()))['f1/full/cold']
    with tempfile.TemporaryDirectory() as raw:
        tmp=Path(raw)
        for family,param,mode in [('full',0,'full'),('scalar',8,'reopen')]:
            model=OpticModel(work,pq/'unused.faiss',family,param)
            for cache in ['cold','shared']:
                record=Recorder(model,mode,cache,tmp);held=set();views=calls=records=payload=0;terminal=[]
                for idx in ix:
                    record.begin()
                    if cache=='cold':held.clear()
                    trace,*_=one(record,graph,jobs[idx][1],(cut['f1'],cut['track']),mode,held,memo=None)
                    assert trace==refs[idx]
                    views+=len(trace);terminal.append(trace[-1])
                    for call in record.groups:
                        calls+=1;records+=len(call['records'])
                        for item in call['records']:
                            source=(source_packets/'blobs'/item['sha256']).read_bytes()
                            assert hashlib.sha256(source).hexdigest()==item['sha256']
                            assert source==(tmp/item['sha256']).read_bytes()
                            payload+=len(source)
                expected[(cache,mode)]=dict(jobs=len(ix),views=views,requests=calls,payload_bytes=payload,
                    application_framed_received=payload+4*records+4*calls,application_framed_sent=5*calls+2*records)
    lines=actual['runs'];assert len(lines)==48
    pairs={}
    for entry in lines:
        key=(entry['profile'],entry['cache'],entry['rep'],entry['mode'])
        assert key not in pairs and entry['seconds']>0
        for k,v in expected[entry['cache'],entry['mode']].items():assert entry[k]==v,(key,k,v,entry[k])
        pairs[key]=entry['seconds']
    report={}
    for profile in PROFILES:
        for cache in ('cold','shared'):
            full=[pairs[profile,cache,i,'full'] for i in range(3)]
            partial=[pairs[profile,cache,i,'reopen'] for i in range(3)]
            diff=[r-f for r,f in zip(partial,full)]
            report[profile+'/'+cache]=dict(full_seconds=full,selective_seconds=partial,
                full_median_seconds=statistics.median(full),selective_median_seconds=statistics.median(partial),
                selective_minus_full_paired_seconds=diff,paired_difference_median_seconds=statistics.median(diff),
                paired_difference_range_seconds=[min(diff),max(diff)])
    summary=dict(separate_physical_cores=(actual['client_physical_core']!=actual['server_physical_core'] if actual['server_physical_core'] is not None else None),timed_streams=len(lines),jobs_per_stream=len(ix),timed_complete_route_matches=len(ix)*len(lines),
                 verified_rpc_accounting={cache+'/'+mode:v for (cache,mode),v in expected.items()},
                 source_600job_full_action_sha256=hashlib.sha256((pq/'actions-full0.json.gz').read_bytes()).hexdigest(),
                 measured_results_sha256=hashlib.sha256(results.read_bytes()).hexdigest(),
                 timings=report)
    output.write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','pq','source_packets','results','output'):p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.work,a.pq,a.source_packets,a.results,a.output)
