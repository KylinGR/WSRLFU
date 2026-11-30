"""Lossless offline replay from public-derived survey receipts. Current-route outcomes are held by a separate oracle instance."""
from pathlib import Path
from collections import defaultdict
import argparse,gzip,hashlib,json
import numpy as np
import experiment as exp
from source import H,O,FIT_IDS,dump,sha
def keys_for(slot,mission):
    return f'{mission}/{slot[0]}/{slot[1]}' if slot is not None else None
def extract(raw):
    archive=json.loads((O/'jobs.json').read_bytes())['jobs'];meta=json.loads((H/'source_layout.json').read_bytes());train={};future={}
    for r in archive:
        dst=train if r['m'] in FIT_IDS else future
        for q in r['slots']:
            if q is not None:
                k=keys_for(q,r['m']);dst[k]=q[2]
    data=H/'offline_inputs';data.mkdir(exist_ok=True)
    for name,records in [('past',train),('field',future)]:
        sizes={m:(raw/'decoded'/m/'prism_position/point/0.0').stat().st_size for m in sorted({k.split('/')[0] for k in records})}
        for m in sizes:
            assert len(list((raw/'decoded'/m/'prism_position/point').glob('[0-9]*')))==1
        dump(data/(name+'.json'),dict(source_outcomes=records,xyz_chunk_bytes=sizes))
    dump(data/'source_hashes.json',dict(legacy_jobs_sha256=sha(O/'jobs.json'),past_source=sha(data/'past.json'),heldout_source=sha(data/'field.json'),public_dataset_revision='af6b6dd6f91696f8ec8c98134e195514834911b2',license='CC BY-SA 4.0'))
class TableSource:
    def __init__(self,folder,allowed):
        self.allowed=set(allowed);is_past=self.allowed.issubset(FIT_IDS)
        assert is_past or not self.allowed.intersection(FIT_IDS)
        item=past_tables(folder,is_past);self.table=item['source_outcomes'];self.sizes=item['xyz_chunk_bytes'];self.blocks={};self.bytes=0;self.calls=0
    def get(self,k):
        mission=k.split('/')[0];assert mission in self.allowed and k in self.table
        block=mission+'/0'
        if block not in self.blocks:self.blocks[block]=1;self.bytes+=self.sizes[mission]
        self.calls+=1;return self.table[k]
from functools import lru_cache
@lru_cache(None)
def past_tables(source,which):return json.loads((source/('past.json' if which else 'field.json')).read_bytes())
def check():
    manifest=json.loads((H/'offline_inputs/source_hashes.json').read_bytes())
    for name,field in [('past','past_source'),('field','heldout_source')]:assert sha(H/'offline_inputs'/(name+'.json'))==manifest[field]
    for name,digest in json.loads((H/'lock.json').read_bytes())['sha256'].items():assert sha(H/name)==digest
def replay():
    check();past=json.loads((H/'calibration_index.json').read_bytes());jobs=json.loads((H/'test_index.json').read_bytes());ref=json.loads((H/'results.json').read_bytes());exp.Source=TableSource
    nums={}
    for m in exp.METHODS:
        v=exp.replay(H/'offline_inputs',past,jobs,m)
        assert v==ref['methods'][m],m
        nums[m]=dict(jobs=len(v['transcripts']),global_reads=v['global_distinct_label_queries'])
    print('All published-derived source decisions, costs, diagnostics and individual transcripts agree:',nums)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--extract-raw',type=Path);args=ap.parse_args()
    if args.extract_raw:extract(args.extract_raw)
    else:replay()
