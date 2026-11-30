"""Verify every file while restoring a separately downloaded native archive into a fresh destination."""
from pathlib import Path
from collections import defaultdict
import argparse,gzip,hashlib,json,os,shutil,tarfile
HERE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser();parser.add_argument('asset',type=Path);parser.add_argument('destination',type=Path);a=parser.parse_args()
    p=HERE/'public';spec=json.loads((p/'asset.json').read_bytes());inventory=json.loads(gzip.decompress((p/'inventory.json.gz').read_bytes()))
    if hashlib.sha256(a.asset.read_bytes()).hexdigest()!=spec['sha256']:raise ValueError('asset mismatch')
    out=a.destination;out.mkdir(parents=True,exist_ok=False);groups=defaultdict(list)
    for rel,h in inventory.items():
        name=Path(rel)
        if name.is_absolute() or '..' in name.parts:raise ValueError(rel)
        if name.suffix!='.json':groups[h].append(out/name)
    with gzip.open(p/'episodes.jsonl.gz','rt') as stream:
        for line in stream:
            rel,content=json.loads(line);b=content.encode();assert hashlib.sha256(b).hexdigest()==inventory[rel]
            dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
    seen=set()
    with tarfile.open(a.asset,'r|gz') as tf:
        for member in tf:
            h=member.name
            if h not in groups or h in seen or not member.isfile():raise ValueError(h)
            b=tf.extractfile(member).read();assert hashlib.sha256(b).hexdigest()==h;seen.add(h);dests=groups[h]
            for i,dest in enumerate(dests):
                dest.parent.mkdir(parents=True,exist_ok=True)
                if i==0:dest.write_bytes(b)
                else:
                    try:os.link(dests[0],dest)
                    except OSError:shutil.copyfile(dests[0],dest)
        assert seen==set(groups)
    for n in ('native_audit.py','geometry_audit.py','plans.json'):shutil.copyfile(HERE/n,out/n)
    print('Verified and restored',len(inventory),'files to',out)
if __name__=='__main__':main()
