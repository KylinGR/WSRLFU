"""Recover publisher scene packages for the eight prespecified external test units."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tarfile
import urllib.request
import time
import xml.etree.ElementTree as ET
import zstandard

BUCKET='https://storage.googleapis.com/molmospaces-mujoco'

def fetch(case):
    row,assets=case
    scene=Path(row['scene_relpath']);stem=scene.stem;folder=scene.parent
    version=row['resource_version']
    target=assets/folder;target.mkdir(parents=True,exist_ok=True)
    package=folder.name+'_'+stem+'.tar.zst'
    url=f'{BUCKET}/{folder}/{version}/{package}'
    paths=[assets/row[k] for k in ('scene_relpath','ceiling_relpath','map_relpath')]
    if all(p.is_file() for p in paths):
        room=[node.get('file') for node in ET.parse(paths[1]).iter() if node.get('file','').startswith(stem+'_assets/')]
        if room and all((target/name).is_file() for name in room):
            return stem,dict(package=package,cached=True)
    req=urllib.request.Request(url,headers={'User-Agent':'reproduction-audit/1'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req,timeout=35) as reply:buf=reply.read()
            break
        except OSError:
            if attempt==4:raise
            time.sleep(attempt+1)
    count=0
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(buf)) as raw,tarfile.open(fileobj=raw,mode='r|') as arc:
        for m in arc:
            if not m.isfile():continue
            rel=Path(m.name)
            if rel.is_absolute() or '..' in rel.parts:raise ValueError(m.name)
            # Objects and textures live in the separate upstream asset collection.
            # This small scene package supplies XML, occupancy and its own room meshes.
            if rel.name in {Path(row[k]).name for k in ('scene_relpath','ceiling_relpath','map_relpath')}:
                dst=target/rel.name
            elif stem+'_assets' in rel.parts:
                dst=target/Path(*rel.parts[rel.parts.index(stem+'_assets'):])
            else:continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            temporary=dst.with_name(dst.name+'.partial')
            temporary.write_bytes(arc.extractfile(m).read())
            if temporary.stat().st_size!=m.size:raise IOError(m.name)
            temporary.replace(dst);count+=1
    rec=dict(package=package,source_bytes=len(buf),extracted=count)
    return stem,rec

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('assets',type=Path)
    a=p.parse_args();manifest=json.loads(a.manifest.read_bytes())
    with ThreadPoolExecutor(8) as ex:
        for x in ex.map(fetch,[(row,a.assets) for row in manifest['splits']['test'][:8]]):print(x,flush=True)
