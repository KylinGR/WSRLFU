"""Independent native-file check, rebuilding the list of old and new names."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import struct

HERE = Path(__file__).resolve().parent


def native_names(path):
    by_visit = defaultdict(lambda: defaultdict(list))
    with ZipFile(path) as archive:
        for item in archive.namelist():
            if not item.endswith('_GT.anno'):
                continue
            room, visit, _, _, _ = item.split('/')
            visit = int(visit[5:])
            data = archive.read(item.replace('_GT.anno', '.pcd'))
            header, pts = data.split(b'DATA binary\n', 1)
            fields = re.search(rb'^FIELDS (.+)$', header, re.M)[1].split()
            widths = list(map(int, re.search(rb'^SIZE (.+)$', header, re.M)[1].split()))
            assert fields[:3]==[b'x', b'y', b'z'] and set(widths)=={4}
            stride = sum(widths)
            for line in archive.read(item).decode().splitlines():
                tokens = line.split()
                if not tokens:
                    continue
                flags = [t.lower() for t in tokens[1:] if t.lower() in ('false', 'true')]
                assert len(flags)==1
                inds = sorted({int(t) for t in tokens[1:] if t.lower() not in ('false','true')})
                raw = [struct.unpack_from('<fff', pts, i * stride) for i in inds]
                valid = [q for q in raw if all(map(math.isfinite,q))]
                if len(valid)>=32:
                    xy = tuple(statistics.median(c) for c in list(zip(*valid))[:2])
                    by_visit[(room,visit)][tokens[0]].append((flags[0]=='true',len(valid),xy))
    return by_visit


def verify(source, report):
    by_visit = native_names(source)
    native = Counter()
    rows = []
    existing = {(r['room'],r['prior'],r['current'],r['name']):r for r in report['records']}
    for (room,now), labels in sorted(by_visit.items()):
        if (room,now+1) not in by_visit:
            continue
        for label,obs in labels.items():
            if not any(not floor for floor,_,_ in obs):
                continue
            key = (room,now,now+1,label)
            curr = by_visit[room,now+1].get(label, [])
            supports = any(not x[0] for x in curr)
            floors = any(x[0] for x in curr)
            cl = {(True,False):'support_only',(True,True):'both',(False,True):'floor_only',(False,False):'neither'}[supports,floors]
            native[cl]+=1
            row=existing[key]
            amb=any(math.dist(a[2],b[2])>.05 for a,b in itertools.combinations(curr,2))
            assert cl==row['category'] and sorted(n for f,n,_ in curr if f)==sorted(row['qualifying_floor_points']) and amb==row['ambiguous']
            rows.append(key)
    assert set(rows)==set(existing) and len(rows)==len(existing)
    return dict(verified_from_original_points_and_annotations=True,native_jobs=len(rows),counts=native)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    args=p.parse_args()
    results=HERE/'results.json'
    result=verify(args.archive,json.loads(results.read_bytes()))
    result['results_sha256']=hashlib.sha256(results.read_bytes()).hexdigest()
    (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
