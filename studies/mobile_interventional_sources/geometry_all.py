"""Reread every pose export offered by the TPAMI authors at a pinned revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from geometry_audit import parse,measure

REV='52729f8c2add1ebd94232ffeb573f8b589d3fbf2'
REPO='ftaioli/pomp_be_pd_dataset'
FILES=('ListView','MatrixG','MatrixL_gt','MatrixL_dt')
HERE=Path(__file__).resolve().parent


def run(work,source_zip):
    work.mkdir(parents=True,exist_ok=True)
    listing=work/'listing.json'
    if not listing.exists():
        with urlopen(f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}',timeout=30) as f: listing.write_bytes(f.read())
    homes=sorted(r['path'] for r in json.loads(listing.read_bytes()) if r['type']=='directory' and r['path'].startswith('Home_'))
    def get(key):
        home,name=key;fname=name+'.txt'; dest=work/home/fname
        if not dest.is_file():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with urlopen(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{home}/{fname}',timeout=60) as f:
                raw=f.read()
            dest.write_bytes(raw)
        return sha256(dest.read_bytes()).hexdigest()
    jobs=[(h,f) for h in homes for f in FILES]
    with ThreadPoolExecutor(12) as pool:hashes=dict(zip(jobs,pool.map(get,jobs)))
    with ZipFile(source_zip) as z:
        sample={s:sha256(z.read('data_samples/'+s+'.txt')).hexdigest() for s in FILES}
    combined=[[],[],[],[]];dedup=[[],[],[],[]];rooms={};identical={};same={};representatives={}
    for home in homes:
        def lines(name):return (work/home/(name+'.txt')).read_text().splitlines()
        pose,graph,gt,dt=parse(lines)
        rooms[home]=measure(pose,graph,gt,dt)
        matches=[s for s in FILES if hashes[home,s]==sample[s]]
        if matches:identical[home]=matches
        key=tuple(hashes[home,f] for f in FILES)
        accumulators=[combined]
        if key in representatives:
            same[home]=representatives[key]
        else:
            representatives[key]=home
            accumulators.append(dedup)
        for destination in accumulators:
            offset=len(destination[0])
            destination[0].extend(pose)
            destination[1].extend([[k+offset if k>=0 else -1 for k in row] for row in graph])
            destination[2].extend(gt);destination[3].extend(dt)
    return {'source_revision':REV,'rooms':rooms,'pooled':measure(*combined),'unique_exports':measure(*dedup),'duplicate_exports':same,'sample_matching_files':identical,
            'source_sha256':{h:{n:hashes[h,n] for n in FILES} for h in homes}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','sample_zip','out'):p.add_argument(k,type=Path)
    args=p.parse_args();rows=run(args.work,args.sample_zip)
    args.out.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
