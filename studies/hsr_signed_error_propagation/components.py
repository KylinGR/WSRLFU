"""Run the supplemental two field-only baselines and two selective appearance gates."""
import argparse
import gzip
import json
from pathlib import Path
from acquire import Context, NativeBroker, PatrolReader, population, run_episode, start


def run(a):
    original=json.loads(gzip.decompress(a.gates.read_bytes()))
    provider=NativeBroker(a.work,a.geometry)
    for room,old,cards,directory,classic,_ in population(a.visual,a.work):
        key=f'{room}/{old}/0.8/full/0/scope'
        ctx=Context(a.prep,room,classic)
        cuts=json.loads((a.prep/'cutoffs'/f'{room}.json').read_bytes())
        for mode in ('always_appearance','always_route','aligned_appearance','strict_appearance','always'):
            reader=PatrolReader(ctx,'full',0)
            episode=run_episode(room,old,start(reader,cards,old,a.prep,room),directory,provider,reader,cuts,mode)
            if mode=='always':assert episode==original['gates'][key][mode]
            else:original['gates'][key][mode]=episode
    a.out.write_bytes(gzip.compress(json.dumps(original,sort_keys=True,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','visual','geometry','prep','gates','out'):
        p.add_argument(name,type=Path)
    run(p.parse_args())
