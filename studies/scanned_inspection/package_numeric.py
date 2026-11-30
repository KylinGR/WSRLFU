"""Remove image, semantic-mask, bounding box, absolute pose and object instance content from study inputs."""
import argparse,gzip,hashlib,json,itertools
from pathlib import Path
import numpy as np
from service import load_trees
from evaluate import farther_than_10cm
from planner import NODES
def write(path,obj):
    with path.open('wb') as raw:
      with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz:gz.write(json.dumps(obj,separators=(',',':')).encode())
def prepare(training,tests,output):
    output.mkdir(parents=True,exist_ok=True);train=[]
    for t in load_trees(training):
        pos={};nodes=[]
        for p in NODES:
            r=t['paths'][p];key=r['pixels'];pos.setdefault(key,len(pos))
            nodes.append([r['symbol'],r['localized'],r['travel'],pos[key]])
        train.append([t['scene'],t['seed'],r['segmentation'] is not None,nodes])
    write(output/'training.json.gz',train)
    results=[]
    for t in load_trees(tests):
        keys=sorted(t['paths'])
        rows=[[k,t['paths'][k]['symbol'],t['paths'][k]['localized'],t['paths'][k]['travel'],t['paths'][k]['blocked'],
               float(np.linalg.norm(np.array(t['paths'][k]['pose'][:3])-t['paths']['']['pose'][:3]))] for k in keys]
        flags={ '/'.join(sorted((a,b))):farther_than_10cm(t,a,b) for a,b in itertools.combinations_with_replacement(keys,2)}
        results.append([t['scene'],t['seed'],rows,flags])
    write(output/'purchased.json.gz',results)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('training',type=Path);p.add_argument('tests',type=Path);p.add_argument('output',type=Path);a=p.parse_args();prepare(a.training,a.tests,a.output)
