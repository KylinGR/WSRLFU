"""Validate every archive against the pinned publisher's LFS hash before extraction."""
import argparse, concurrent.futures, hashlib, json, shutil, subprocess
from pathlib import Path
from urllib.request import Request, urlopen
from download import BASE, REV, HERE, obtain

TOPICS=['anymal_command_twist','prism_position']


def publisher_catalog(cache):
    path=cache/'publisher.json'
    if not path.exists():
        subprocess.run(['curl','--fail','--retry','4','--retry-all-errors','--silent','--show-error',
            'https://huggingface.co/api/datasets/leggedrobotics/grand_tour_dataset/revision/'+REV+'?blobs=true','-o',str(path)],check=True)
    data=json.loads(path.read_bytes())
    assert data['sha']==REV
    return {r['rfilename']:r for r in data['siblings']}


def fetch_mission(mission, cache, entries):
    rows=[]
    for topic in TOPICS:
        rel=f'{mission}/data/{topic}.tar'
        if rel not in entries:
            rows.append(dict(mission=mission,topic=topic,status='not released'));continue
        item=entries[rel];expected=item['lfs']['sha256']
        target=cache/'archives'/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        ok=lambda p:p.exists() and p.stat().st_size==item['size'] and hashlib.sha256(p.read_bytes()).hexdigest()==expected
        if not ok(target):
            temp=target.with_suffix('.repair')
            for attempt in range(4):
                try:
                    req=Request(BASE+rel+f'?download=true&sourcecheck={attempt}',headers={'Accept-Encoding':'identity'})
                    with urlopen(req,timeout=80) as f,temp.open('wb') as out:shutil.copyfileobj(f,out)
                    if ok(temp):break
                except OSError:
                    continue
            if not ok(temp):raise RuntimeError('Unable to verify official archive '+rel)
            temp.replace(target)
        result=obtain((mission,topic,cache,None));assert result['sha256']==expected
        result['verified_publisher_lfs']=True
        rows.append(result)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);a=p.parse_args()
    catalog=json.loads((HERE/'catalog.json').read_bytes())
    a.cache.mkdir(parents=True,exist_ok=True)
    entries=publisher_catalog(a.cache)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        rows=[x for g in pool.map(lambda r:fetch_mission(r['id'],a.cache,entries),catalog) for x in g]
    (a.cache/'sources.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
    print('Verified archived topics',sum(r.get('verified_publisher_lfs',False) for r in rows),'/',len(rows))
