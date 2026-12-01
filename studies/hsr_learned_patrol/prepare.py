"""Split frozen author-source learned features so a controller can open just one acquired surface."""
import argparse,json
from pathlib import Path
import numpy as np

def read(path):return json.loads(path.read_bytes())

def run(v,e,out):
    for room in sorted(p.name for p in (v/'dispatch').iterdir() if p.is_dir()):
        for file in sorted((e/'proposals'/room).glob('scene*.npz')):
            visit=int(file.stem[5:])
            with np.load(v/'candidates'/room/file.name) as old,np.load(file) as deep:
                for plane in np.unique(old['plane']):
                    ix=old['plane']==plane
                    dst=out/'surfaces'/room/str(visit)/f'{int(plane)}.npz'
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    np.savez(dst,center=old['center'][ix],emb=deep['emb'][ix])
        for source in sorted((v/'dispatch'/room).glob('*.json')):
            old=int(source.stem.split('_')[0]);meta=read(v/'evaluation'/room/f'scene{old}.json')
            with np.load(e/'cards'/room/f'scene{old}.npz') as arr:
                rows=read(source);keys=[];features=[]
                for c in rows:
                    ix=[i for i,m in enumerate(meta) if m['name']==c['name'] and m['p']==c['plane'] and np.allclose(m['xy'],c['xy'],rtol=0,atol=1e-8)]
                    assert len(ix)==1;keys.append(c['name']);features.append(arr['emb'][ix[0]])
                file=out/'old'/room/f'{old}.npz';file.parent.mkdir(parents=True,exist_ok=True)
                np.savez(file,names=keys,emb=np.asarray(features,dtype=np.float32))
        names=[];allrows=[]
        for source in sorted((e/'cards'/room).glob('scene*.npz'),key=lambda p:int(p.stem[5:])):
            meta=read(v/'evaluation'/room/f'{source.stem}.json')
            with np.load(source) as arr:
                assert len(meta)==len(arr['emb'])
                names.extend(m['name'] for m in meta);allrows.extend(arr['emb'])
        file=out/'library'/f'{room}.npz';file.parent.mkdir(parents=True,exist_ok=True);np.savez(file,names=names,emb=allrows)
        dst=out/'cutoffs';dst.mkdir(exist_ok=True,parents=True)
        (dst/f'{room}.json').write_text(json.dumps(read(e/'seals'/f'{room}.json')['cuts']['fusion'],sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('visual','encoded','out'):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.visual,a.encoded,a.out)
