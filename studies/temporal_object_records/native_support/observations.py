"""Map source tar offsets to the four buffered camera packets. Never read a mask to select a packet."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import tarfile

NAMES = ('alma','anto','pare','rx2','sarmis')
TRAIN = NAMES[:2]
HERE = Path(__file__).resolve().parent

def get_bytes(stream, entry):
    offset, size = entry
    stream.seek(offset)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('Incomplete source member')
    return data

def inventory(tar_path, out, training_prefix=False):
    images, masks, metadata = {}, {}, {}
    with tarfile.open(tar_path, 'r:') as archive:
        for member in archive:
            if training_prefix and 'pare-s1' in Path(member.name).parts:
                break
            if not member.isfile():
                continue
            p = Path(member.name)
            info = [member.offset_data,member.size]
            if p.name.endswith('_intensity.png'):
                images[str(p.parent / p.name.split('_')[0])] = info
            elif p.name.endswith('_labels.txt'):
                masks[str(p.parent / p.name.split('_')[0])] = info
            elif p.suffix=='.txt' and p.name not in ('README.txt','readme.txt'):
                metadata[str(p)] = info
    groups=[]
    stats={}
    with tar_path.open('rb') as stream:
        for name, ref in sorted(metadata.items()):
            path=Path(name)
            session=path.parent.name
            home=session.split('-')[0]
            if home not in NAMES:
                continue
            direction = [4,2,1,3] if home=='sarmis' else [2,1,4,3]
            recording=str(path.parent/path.stem)
            counter=Counter()
            buckets=defaultdict(dict)
            for line in get_bytes(stream,ref).decode().splitlines():
                if not line.strip() or line.startswith('#'):
                    continue
                fields=line.split()
                if len(fields)!=9 or not fields[1].startswith('RGBD_'):
                    continue
                oid=int(fields[0])
                device=int(fields[1].split('_')[-1])
                key=f'{recording}/{oid}'
                buckets[(oid-1)//4][oid]=(device,int(fields[-1]),images.get(key),masks.get(key))
            last=None
            for block, obs in sorted(buckets.items()):
                counter['all_blocks']+=1
                if set(obs)!=set(range(block*4+1,block*4+5)) or {r[0] for r in obs.values()}!=set(direction):
                    counter['incomplete_sensor_ids']+=1
                    continue
                if any(not r[2] or not r[3] for r in obs.values()):
                    counter['missing_members']+=1
                    continue
                stamps=[r[1] for r in obs.values()]
                anchor=max(stamps)
                if anchor-min(stamps)>1500000:
                    counter['over_150ms']+=1
                    continue
                if counter['selected']>=60:
                    counter['recording_cap']+=1
                    continue
                if last is not None and anchor-last<10000000:
                    counter['spacing']+=1
                    continue
                last=anchor
                counter['selected']+=1
                by_cam={cam:[oid,stamp,im,mask] for oid,(cam,stamp,im,mask) in obs.items()}
                groups.append(dict(home=home,recording=recording,block=block,cam_ids=direction,
                                   anchor=anchor,views=[by_cam[d] for d in direction]))
            stats[recording]=dict(counter)
    out.write_text(json.dumps({'groups':groups,'recordings':stats},separators=(',',':'))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tar',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--training-prefix',action='store_true')
    a=p.parse_args()
    inventory(a.tar,a.out,a.training_prefix)
