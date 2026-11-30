"""List original front-camera poses and timestamps without opening current category images or masks."""
from collections import defaultdict
from pathlib import Path
import argparse,json,re,tarfile
import numpy as np
def prepare(tar):
    entries=defaultdict(dict);meta={}
    with tarfile.open(tar,'r:') as z:
        for m in z:
            if not m.isfile() or 'sarmis-s' not in m.name:continue
            p=Path(m.name);match=re.fullmatch(r'(\d+)_(intensity.png|depth.png|labels.txt)',p.name)
            if match:entries[str(p.parent/str(int(match[1])))][match[2].split('.')[0]]=[m.offset_data,m.size]
            elif p.name.endswith('_labelled.txt'):meta[str(p)]=z.extractfile(m).read().decode()
    rec={}
    for name,content in sorted(meta.items()):
        p=Path(name);session=p.parent.name[-1];room,passnum=p.name.replace('_labelled.txt','').rsplit('_',1);poses=[]
        for ln in content.splitlines():
            row=ln.split()
            if len(row)!=9 or row[1]!='RGBD_1':continue
            oid=int(row[0]);ofs=entries.get(str(p.with_suffix('')/str(oid)),{})
            if set(ofs)!={'labels','intensity','depth'}:continue
            poses.append({'time':int(row[-1]),'id':oid,'pose':list(map(float,row[2:8])),'offsets':ofs})
        poses.sort(key=lambda x:x['time'])
        indices=np.unique(np.rint(np.linspace(0,len(poses)-1,min(24,len(poses)))).astype(int)) if poses else []
        rec['/'.join((session,room,passnum))]=dict(session=session,room=room,passnum=passnum,original_front=len(poses),first=poses[0]['time'] if poses else None,last=poses[-1]['time'] if poses else None,packets=[poses[i] for i in indices])
    return rec
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tar',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(prepare(a.tar),separators=(',',':'))+'\n')
