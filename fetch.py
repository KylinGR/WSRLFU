"""Obtain the GitHub Release simulation records and pinned optional upstream dependencies."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import os
import shutil
import tarfile
import tempfile
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parent
PUBLIC_REPO="KylinGR/WSRLFU"
GO2_REV="211d5bff1f5ca371b1876a30d2357873fce7a65b"
GO2_ARCHIVE_SHA="4da2b469527738dcde0e896cfa8f487c1f54b63600f21ff72639398381ab41ad"
PYPI={
    "pomdp-py-1.3.5.1.tar.gz":("https://files.pythonhosted.org/packages/3d/16/c894dc0642f6178c57b8a78914ba77837c75b8beb083f5b1055d63bd50e1/pomdp-py-1.3.5.1.tar.gz","4848375bc46b748381188289f0b1782006aed4709ce8523b1a3bb3d85cf13144"),
    "pomdp_py-1.3.5.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl":("https://files.pythonhosted.org/packages/f0/8f/38f058a36f62ce6a626910a1d0abcdb5ed1c898808caecced7ccbf8c5fa7/pomdp_py-1.3.5.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl","7a5e774c215e2e94fdadd77fed6f3b300cba02978bcb5a92b84d913864bc831b"),
    "tqdm-4.67.1-py3-none-any.whl":("https://files.pythonhosted.org/packages/d0/30/dc54f88dd4a2b5dc8a0279bdd7270e735851848b762aeb1c1184ed1f6b14/tqdm-4.67.1-py3-none-any.whl","26445eca388f82e72884e0d580d5464cd801a3ea01e63e5601bdff9ba6a48de2")
}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def download(url,dest,expected):
    if dest.exists() and sha(dest)==expected:return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as file:
        tmp=Path(file.name)
        try:
            with urlopen(Request(url,headers={'User-Agent':'WSRLFU-reproduction'}),timeout=120) as resp:
                shutil.copyfileobj(resp,file)
        except BaseException:
            tmp.unlink(missing_ok=True);raise
    if sha(tmp)!=expected:tmp.unlink();raise ValueError(f'Checksum mismatch at {url}')
    os.replace(tmp,dest)

def install(archive,entry):
    if sha(archive)!=entry['sha256']:raise ValueError('Archive checksum mismatch: '+archive.name)
    expected=entry['files']
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp=Path(tmp);seen=set()
        with tarfile.open(archive,'r|gz') as tf:
            for m in tf:
                rel=m.name
                if rel in seen or rel not in expected or not m.isfile() or PurePosixPath(rel).is_absolute() or '..' in PurePosixPath(rel).parts:
                    raise ValueError(f'Unexpected archive entry {rel}')
                tgt=tmp/rel;tgt.parent.mkdir(parents=True,exist_ok=True)
                with tgt.open('xb') as f:shutil.copyfileobj(tf.extractfile(m),f)
                if sha(tgt)!=expected[rel]:raise ValueError('Member checksum mismatch: '+rel)
                seen.add(rel)
        if seen!=set(expected):raise ValueError('Incomplete asset: '+archive.name)
        for rel in seen:
            target=ROOT/rel
            if target.exists() and sha(target)!=expected[rel]:raise FileExistsError(rel)
        for rel in sorted(seen):
            target=ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():(tmp/rel).rename(target)

def go2(cache):
    archive=cache/'go2-upstream.tar.gz'
    download('https://codeload.github.com/FERBIN12/go2-quadruped-locomotion-mujoco/tar.gz/'+GO2_REV,archive,GO2_ARCHIVE_SHA)
    inventory=json.loads((ROOT/'studies/priority_patrol/lock.json').read_text())['files']
    vendor=ROOT/'studies/dog_passage/vendor'
    prefix='go2-quadruped-locomotion-mujoco-'+GO2_REV+'/'
    with tarfile.open(archive) as tf:
        for member in tf:
            if not member.isfile() or not member.name.startswith(prefix):continue
            name=member.name[len(prefix):]
            if name=='policy/go2_policy.onnx':out='go2_policy.onnx'
            elif name=='deploy/go2_runtime.py':out='go2_runtime.py'
            elif name.startswith('assets/unitree_go2/'):out=name.removeprefix('assets/')
            elif name=='LICENSE':out='LICENSE'
            else:continue
            target=vendor/out;rel=target.relative_to(ROOT).as_posix()
            if rel not in inventory and out not in ('LICENSE','unitree_go2/LICENSE'):continue
            raw=tf.extractfile(member).read()
            if rel in inventory and hashlib.sha256(raw).hexdigest()!=inventory[rel]:raise ValueError(rel)
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    assert all((ROOT/n).is_file() and sha(ROOT/n)==h for n,h in inventory.items() if n.startswith('studies/dog_passage/vendor/'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('content',choices=['primary','simulation','go2','planner'])
    p.add_argument('--from-directory',type=Path,help='Use pre-downloaded GitHub Release files')
    p.add_argument('--release-tag',default='patrol-v1.0.0',help='Release containing the original patrol data (default patrol-v1.0.0)')
    args=p.parse_args();cache=ROOT/'.inputs';cache.mkdir(exist_ok=True)
    if args.content=='go2':go2(cache);return
    if args.content=='planner':
        for name,(url,h) in PYPI.items():download(url,ROOT/'studies/online_inspection_planner/vendor'/name,h)
        return
    entries=json.loads((ROOT/'data_manifest.json').read_text())
    for n,entry in entries.items():
        if args.content=='primary' and n.startswith('inspection-'):continue
        f=(args.from_directory or cache)/n
        if args.from_directory is None:
            segment='download/'+args.release_tag if args.release_tag else 'latest/download'
            download(f'https://github.com/{PUBLIC_REPO}/releases/{segment}/{n}',f,entry['sha256'])
        install(f,entry);print(n,len(entry['files']),'verified')
if __name__=='__main__':main()
