"""Restore optional upstream motor assets at immutable revisions for a new native integration."""
from pathlib import Path
import hashlib,io,json,tarfile,urllib.request
ROOT=Path(__file__).resolve().parent
REV='211d5bff1f5ca371b1876a30d2357873fce7a65b'
ARCHIVE='4da2b469527738dcde0e896cfa8f487c1f54b63600f21ff72639398381ab41ad'
def main():
    gems=json.loads((ROOT/'studies/onboard_temporal_orders/lock.json').read_text())['files']
    names={n.removeprefix('studies/dog_passage/vendor/'):n for n in gems if n.startswith('studies/dog_passage/vendor/')}
    with urllib.request.urlopen('https://codeload.github.com/FERBIN12/go2-quadruped-locomotion-mujoco/tar.gz/'+REV,timeout=120) as f:buf=f.read()
    if hashlib.sha256(buf).hexdigest()!=ARCHIVE:raise ValueError('Upstream archive failed verification')
    with tarfile.open(fileobj=io.BytesIO(buf)) as tf:
        for m in tf:
            if not m.isfile():continue
            tail=m.name.partition('/')[2]
            key={'deploy/go2_runtime.py':'go2_runtime.py','policy/go2_policy.onnx':'go2_policy.onnx'}.get(tail,tail.removeprefix('assets/'))
            if key not in names:continue
            dest=ROOT/names[key];dest.parent.mkdir(parents=True,exist_ok=True);b=tf.extractfile(m).read()
            if hashlib.sha256(b).hexdigest()!=gems[names[key]]:raise ValueError(key)
            dest.write_bytes(b)
    for key,rel in names.items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=gems[rel]:raise ValueError(key)
    print(len(names),'verified upstream assets')
if __name__=='__main__':main()
