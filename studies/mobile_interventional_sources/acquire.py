"""Read the official comparison archive and produce isolated inputs from recorded AVD views."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import tarfile
from urllib.request import Request, urlopen
import time

ORIGIN = 'https://github.com/JanFabianSchmid/RL_for_AVOS.git'
REVISION = '86f684643cab23337d3aca5deb6e164fae52c63b'
PUBLISHER = 'https://drive.usercontent.google.com/download?id=1VflwmxfLVTee7fDm_eR2xGz9CrrerdzF&export=download&confirm=t'
SIZE = 6364850522
BLOCK = 8 << 20


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')


def fetch(work, workers):
    chunks = work / 'chunks'
    chunks.mkdir(parents=True, exist_ok=True)

    def download(start):
        end = min(SIZE, start + BLOCK) - 1
        path = chunks / str(start)
        count = end - start + 1
        if path.exists() and path.stat().st_size == count:
            return
        for attempt in range(6):
            try:
                req = Request(PUBLISHER + '&avdchunk=' + str(start), headers={'Range': f'bytes={start}-{end}'})
                with urlopen(req, timeout=100) as f:
                    if f.status != 206 or f.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                        raise ValueError('Unexpected range response')
                    data = f.read()
                if len(data) != count:
                    raise ValueError('Incomplete response')
                tmp = path.with_suffix('.part')
                tmp.write_bytes(data)
                tmp.replace(path)
                return
            except (OSError, ValueError):
                if attempt == 5:
                    raise
                time.sleep(attempt + 1)

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(download, range(0, SIZE, BLOCK)):
            pass
    archive = work / 'ActiveVisionDataset.tar.gz'
    temporary = archive.with_suffix('.incomplete')
    with temporary.open('wb') as out:
        for start in range(0, SIZE, BLOCK):
            out.write((chunks / str(start)).read_bytes())
    if temporary.stat().st_size != SIZE:
        raise ValueError('Incorrect archive size')
    temporary.replace(archive)
    return archive


def split(archive, work):
    """Separate test labels from the actor. Never deserialize downloaded model weights or pickles."""
    counts = Counter()
    files = {}
    scene_list = []
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            name = member.name.removeprefix('./')
            if not member.isfile():
                continue
            counts['all_files'] += 1
            parts = Path(name).parts
            if len(parts) >= 3:
                counts['rgb_frames'] += int(parts[2] == 'jpg_rgb')
                counts['depth_frames'] += int(parts[2] == 'high_res_depth')
            if not re.fullmatch(r'ActiveVisionDataset/Home_\d{3}_\d+/annotations_new\.json', name):
                continue
            scene = parts[1]
            if scene in scene_list:
                raise ValueError(f'Duplicate scene record {scene}')
            scene_list.append(scene)
            raw = tar.extractfile(member).read()
            files[name] = {'bytes':len(raw), 'sha256':hashlib.sha256(raw).hexdigest()}
            store = work/'source_members'; store.mkdir(parents=True, exist_ok=True)
            (store/(scene+'.json')).write_bytes(raw)
            source = json.loads(raw)
            graph, optics, masks = {}, {}, {}
            for image, row in source.items():
                graph[image] = [row.get('rotate_cw',''), row.get('rotate_ccw','')]
                # Upstream get_object_candidates returns fields 0..7. Never expose extra entries.
                prediction = row.get('faster_rcnn_proposals')
                optics[image] = prediction[:8] if prediction is not None else None
                masks[image] = row['bounding_boxes']
                counts['views'] += 1
                counts['frames_with_faster_rcnn'] += optics[image] is not None
            for image, proposal in optics.items():
                if Path(image).name != image: raise ValueError(image)
                dump(work/'optics'/scene/(image+'.json'),proposal)
            for sub, data in [('graph',graph),('reference',masks)]:
                dump(work/sub/(scene+'.json'),data)
    with archive.open('rb') as source:
        sha = hashlib.sha256()
        for chunk in iter(lambda:source.read(8<<20),b''):
            sha.update(chunk)
    summary = {'archive_bytes':archive.stat().st_size, 'archive_sha256':sha.hexdigest(),
               'record_members':files, 'scenes':sorted(scene_list), 'counts':dict(counts)}
    dump(work/'source_index.json',summary)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--workers',type=int,default=20)
    args = p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    source = args.archive or fetch(args.work,args.workers)
    if source.stat().st_size != SIZE: raise ValueError('Delta from author-published archive size')
    print(json.dumps(split(source,args.work),sort_keys=True))
