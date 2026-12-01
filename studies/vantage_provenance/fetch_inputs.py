"""Fetch train XML and only the upstream scene/mesh files needed by the fixed pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import time
from pathlib import Path
import runpy
import shutil
import sys
import tarfile
import types
from urllib.parse import quote
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import zstandard
from scene_packages import BUCKET, fetch


def extract(source, destination, keep):
    with zstandard.ZstdDecompressor().stream_reader(source) as raw, tarfile.open(fileobj=raw,mode='r|') as archive:
        for member in archive:
            rel=Path(member.name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError(member.name)
            if not member.isfile() or rel not in keep: continue
            target=destination/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_name(target.name+'.partial')
            with temporary.open('wb') as out:
                shutil.copyfileobj(archive.extractfile(member),out)
            if temporary.stat().st_size!=member.size:raise IOError(member.name)
            temporary.replace(target)
    missing=[str(p) for p in keep if not (destination/p).is_file()]
    if missing: raise ValueError(missing[:4])


def ranged_archive(url,cache):
    cache.parent.mkdir(parents=True,exist_ok=True)
    with urlopen(Request(url,method='HEAD'),timeout=40) as r:
        total=int(r.headers.get('x-goog-stored-content-length') or r.headers['Content-Length'])
    if cache.is_file() and cache.stat().st_size==total:return cache
    tmp=cache.with_suffix('.incomplete')
    size=8*1024*1024
    def piece(start):
        end=min(start+size,total)-1
        for attempt in range(6):
            try:
                req=Request(url+'?offset='+str(start),headers={'Range':f'bytes={start}-{end}'})
                with urlopen(req,timeout=35) as r:
                    assert r.headers.get('Content-Range')==f'bytes {start}-{end}/{total}'
                    buf=r.read()
                if len(buf)!=end-start+1:raise IOError('truncated publisher range')
                with tmp.open('r+b') as out:out.seek(start);out.write(buf)
                return
            except (OSError,AssertionError):
                if attempt==5:raise
                time.sleep(1+attempt)
    with tmp.open('wb') as f:f.truncate(total)
    with ThreadPoolExecutor(6) as pool:list(pool.map(piece,range(0,total,size)))
    tmp.replace(cache)
    return cache


def main(a):
    manifest=json.loads(a.manifest.read_bytes())
    def train(row):
        rel=Path(row['scene_relpath']);dst=a.assets/rel
        if dst.is_file():return
        archive=rel.parent.name+'_'+rel.stem+'.tar.zst'
        url=f"{BUCKET}/{rel.parent}/{row['resource_version']}/{archive}"
        with urlopen(url,timeout=90) as f:buf=f.read()
        extract(io.BytesIO(buf),dst.parent,{Path(rel.name)})
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(train,manifest['splits']['train']))
        list(ex.map(fetch,[(r,a.assets) for r in manifest['splits']['test'][:8]]))

    # Stage the *original* THOR package members that the native XML actually uses.
    # All names are taken before loading any rendered visibility or test labels.
    root=(a.assets/'objects/thor').resolve();need={}
    for row in manifest['splits']['test'][:8]:
        xml=a.assets/row['ceiling_relpath']
        for node in ET.parse(xml).iter():
            ref=node.get('file')
            if not ref:continue
            dst=(xml.parent/ref).resolve()
            if dst.is_file():continue
            rel=dst.relative_to(root)
            group=rel.parts[0]
            package='thor_SkyBox/Sky.tar.zst' if group=='SkyBox' else f'thor_{group}.tar.zst'
            need.setdefault(package,set()).add(rel)
    def objects(item):
        package,members=item
        url=f'{BUCKET}/objects/thor/20251117/'+quote(package)
        if package=='thor_Textures.tar.zst':
            archive=ranged_archive(url,a.output.parent/'downloads'/package)
            with archive.open('rb') as f:extract(f,root,members)
        else:
            with urlopen(url,timeout=180) as f:extract(f,root,members)
    with ThreadPoolExecutor(min(4,a.workers)) as ex:
        list(ex.map(objects,need.items()))

    # Delegate every naming, prevalence and selection operation to the upstream curator.
    # Its installer callback is a pre-existing-file check after direct acquisition.
    if not a.output.parent.exists():a.output.parent.mkdir(parents=True)
    stub=types.ModuleType('molmo_spaces.utils.lazy_loading_utils')
    def require(path):
        if not path.is_file():raise FileNotFoundError(path)
    stub.install_scene_from_path=require
    sys.modules[stub.__name__]=stub
    cache=a.output.parent/'inventory_cache'
    sys.argv=['build_training_inventory.py','--manifest',str(a.manifest),'--cache',str(cache),
              '--assets',str(a.assets),'--output',str(a.output),'--vocabulary-size','24']
    runpy.run_path(str(a.repo/'scripts/prepare_procthor/build_training_inventory.py'),run_name='__main__')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','manifest','assets','output'):p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=8)
    main(p.parse_args())
