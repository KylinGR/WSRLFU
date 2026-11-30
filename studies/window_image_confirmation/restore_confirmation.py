"""Restore six source blocks into an empty experiment tree, verify original digests, and prepare both audits."""
from pathlib import Path
from collections import defaultdict
import argparse,gzip,hashlib,json,os,shutil,tarfile
H=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser();parser.add_argument('asset_directory',type=Path);parser.add_argument('destination',type=Path);args=parser.parse_args()
    out=args.destination;out.mkdir(parents=True,exist_ok=False);study=out/'window_image_confirmation';study.mkdir()
    old=out/'window_belief_search';old.mkdir();shutil.copyfile(H.parent/'window_belief_search/native_audit.py',old/'native_audit.py')
    for name in ('audit.py','complete.json'):shutil.copyfile(H/name,study/name)
    total=0
    for spec in json.loads((H/'public/assets.json').read_bytes()):
        source=H/'public'/f"{spec['id']:02d}";archive=args.asset_directory/spec['name']
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==spec['sha256']
        inventory=json.loads(gzip.decompress((source/'inventory.json.gz').read_bytes()));groups=defaultdict(list)
        for rel,h in inventory.items():
            p=Path(rel)
            if p.is_absolute() or '..' in p.parts:raise ValueError(rel)
            if p.suffix!='.json':groups[h].append(study/p)
        with gzip.open(source/'episodes.jsonl.gz','rt') as f:
            for line in f:
                rel,raw=json.loads(line);b=raw.encode();assert hashlib.sha256(b).hexdigest()==inventory[rel]
                dest=study/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
        seen=set()
        with tarfile.open(archive,'r|gz') as tf:
            for member in tf:
                h=member.name
                if h not in groups or h in seen or not member.isfile():raise ValueError(h)
                b=tf.extractfile(member).read();assert hashlib.sha256(b).hexdigest()==h;seen.add(h)
                for j,dest in enumerate(groups[h]):
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if not j:dest.write_bytes(b)
                    else:
                        try:os.link(groups[h][0],dest)
                        except OSError:shutil.copyfile(groups[h][0],dest)
        assert seen==set(groups);total+=len(inventory);print('Verified',spec['name'],len(inventory),'files',flush=True)
    print('Restored',total,'files. Run',study/'audit.py')
if __name__=='__main__':main()
