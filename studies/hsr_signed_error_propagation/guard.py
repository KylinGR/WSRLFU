"""Re-run the eight joint policies with only their granted learned surface files present."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from acquire import Context, NativeBroker, PatrolReader, population, run_episode, start


def link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.symlink_to(src.resolve())


def run(a):
    sealed=json.loads(gzip.decompress(a.sealed.read_bytes()))['gates']
    counts=Counter()
    for room,old,cards,directory,classic,_ in population(a.visual,a.work):
        key=f'{room}/{old}/0.8/full/0/scope'
        for mode,ep in sealed[key].items():
            allowed={f"{room}/{day['visit']}/{p}" for day in ep['dates'] for p in day['opened']}
            provider=NativeBroker(a.work,a.geometry,allowlist=allowed)
            with TemporaryDirectory() as d:
                root=Path(d)
                for f in (a.prep/'library').glob('*.npz'):
                    if f.stem!=room:link(f,root/'library'/f.name)
                link(a.prep/'old'/room/f'{old}.npz',root/'old'/room/f'{old}.npz')
                cuts=json.loads((a.prep/'cutoffs'/f'{room}.json').read_bytes())
                for label in allowed:
                    f=a.prep/'surfaces'/f'{label}.npz'
                    if f.exists():link(f,root/'surfaces'/f'{label}.npz')
                ctx=Context(root,room,classic)
                for x in (a.prep/'surfaces'/room).glob('*/*.npz'):
                    relative=x.relative_to(a.prep)
                    if not (root/relative).exists():counts['absent_learned_surface_files']+=1
                for day in ep['dates']:
                    dated=f"{room}/{day['visit']}/"
                    denied=next((k for k in provider.manifest if k.startswith(dated) and k not in allowed),None)
                    if denied is not None:
                        r,dt,p=denied.split('/')
                        try:provider._read(r,int(dt),int(p))
                        except PermissionError:counts['native_denials_tested']+=1
                        else:raise AssertionError(denied)
                reader=PatrolReader(ctx,'full',0)
                actual=run_episode(room,old,start(reader,cards,old,root,room),directory,provider,reader,cuts,mode)
                assert actual==ep,(key,mode)
                counts['identical_complete_histories']+=1
                counts['native_clouds_hashed']+=provider.read_count
                counts['learned_surfaces_read']+=len(ctx.purchased)
    a.out.write_text(json.dumps(counts,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','visual','geometry','prep','sealed','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
