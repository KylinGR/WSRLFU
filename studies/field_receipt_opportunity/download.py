"""Fetch only two official public topics per named physical deployment."""
import argparse, concurrent.futures, hashlib, json, shutil, tarfile, time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
REV='af6b6dd6f91696f8ec8c98134e195514834911b2'
BASE=f'https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/{REV}/'


def obtain(job):
    mission, topic, folder, old = job
    sub=f'{mission}/data/{topic}.tar'
    dest=folder/'archives'/sub
    dest.parent.mkdir(parents=True,exist_ok=True)
    if old is not None and not dest.exists() and (old/sub).exists():
        shutil.copyfile(old/sub,dest)
    if not dest.exists():
        for attempt in range(3):
            try:
                with urlopen(BASE+sub,timeout=55) as resp, dest.with_suffix('.partial').open('wb') as out:
                    shutil.copyfileobj(resp,out)
                dest.with_suffix('.partial').replace(dest)
                break
            except HTTPError as e:
                if e.code==404:return dict(mission=mission, topic=topic,status='not released',code=404)
                if attempt==2:raise
            except OSError:
                if attempt==2:raise
    decoded=folder/'decoded'/mission
    decoded.mkdir(parents=True,exist_ok=True)
    with tarfile.open(dest) as arc:
        for item in arc:
            assert (item.isfile() or item.isdir()) and (decoded/item.name).resolve().is_relative_to(decoded.resolve())
            arc.extract(item,decoded)
    return dict(mission=mission, topic=topic, status='downloaded', bytes=dest.stat().st_size, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('--existing',type=Path)
    args=p.parse_args();catalog=json.loads((HERE/'catalog.json').read_text())
    jobs=[(r['id'],t,args.cache,args.existing) for r in catalog for t in ['anymal_command_twist','prism_position']]
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        results=list(ex.map(obtain,jobs))
    (args.cache/'sources.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
    print('Released topics',sum(r['status']=='downloaded' for r in results),'/',len(results))
