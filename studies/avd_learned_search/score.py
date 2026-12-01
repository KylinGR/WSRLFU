"""Score sealed original endpoints, physical route changes, and actual sparse author crop traffic."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from optics import Gallery,overlap,read
from prepare import GROUPS
from search import STOP


def official(obj,p,truth):
    accept=next((g for g in [{15,28,29,30,31},{22,23,24},{10,11}] if obj in g),{obj})
    convert=lambda box:[int(v*600/1920) for v in box[:4]]
    return any(int(z[4]) in accept and overlap(convert(p),convert(z))>.3 for z in truth)


def score(work,trace,out):
    groups=read(work/'test_jobs.json');truth=read(work/'test_evaluation.json');source=read(work/'source.json')
    book=[(g,*j) for g in GROUPS for j in groups[g]]
    plans=json.loads(gzip.decompress(trace.read_bytes()));gallery=Gallery(work)
    results={};pairs={}
    for key,rows in plans.items():
        op,b,mode,caching=key.split('/');b=int(b)
        tab=defaultdict(Counter);paired=Counter();seen_headers=set();seen_grants=set()
        ref=plans[f'{op}/0/full/cold'];detector=plans[f'{op}/0/detector/cold']
        for idx,((grp,s,name,obj,start),entry) in enumerate(zip(book,rows)):
            voters=truth[s];events=entry['events'];lastframe,why,box=events[-1]
            assert events[0][0]==start and len(rows)==600
            detected={int(z[4]) for z in voters[lastframe] if box and overlap(box,z[:4])>.3}
            terminal=why==STOP;correct=terminal and obj in detected
            c=Counter(episodes=1,steps=len(events)-1,view_purchases=len(events),
                      distinct_acquired_views=len({a[0] for a in events}),signed=terminal,correct=correct,
                      wrong_other_identity=terminal and not correct and bool(detected),
                      unconfirmed_with_target=terminal and not correct and not detected and any(int(z[4])==obj for z in voters[lastframe]),
                      unconfirmed_without_target=terminal and not correct and not detected and not any(int(z[4])==obj for z in voters[lastframe]),
                      open=not terminal,correct_iou50=bool(terminal and any(int(z[4])==obj and overlap(box,z[:4])>.50 for z in voters[lastframe])),
                      native_style_class_group_iou30=bool(terminal and official(obj,box,voters[lastframe])),
                      acquired_any_target_annotation=any(any(int(z[4])==obj for z in voters[e[0]]) for e in events),
                      full_scene_contains_target=any(any(int(z[4])==obj for z in boxes) for boxes in voters.values()),
                      obs_with_usable_scores=entry['available'],ambiguous_fallback=entry['ambiguous_fallback'],
                      certified_steps=entry['certified_actions'])
            headers=set(entry['headers']);grants=set(entry['purchases'])
            # Actual per-job invoices plus amortized (test sequence, separately declared) sensitivity.
            # The latter charges each header/template once across all 600 published jobs in their original order.
            if caching=='shared':
                h=headers-seen_headers;f=grants
                assert not seen_grants.intersection(grants)
            else:
                h=headers;f=grants
            hc=sum(gallery.price(k,b,mode) for k in h);fc=sum(gallery.price(k,b,'full') for k in f)
            c.update(headers=len(h),exact_grants=len(f),header_bytes=hc,exact_bytes=fc,read_bytes=hc+fc)
            seen_headers.update(headers);seen_grants.update(grants)
            for nm in ('all',grp,s):tab[nm].update(c)
            for baseline,tag in ((ref,'full'),(detector,'detector')):
                other=baseline[idx]['events']
                same=events==other;paired[tag+'_identical_route_and_report']+=same
                paired[tag+'_different_first_decision']+=events[0]!=other[0]
                paired[tag+'_different_view_sequence']+=[x[0] for x in events]!=[x[0] for x in other]
                paired[tag+'_different_final_report']+=(events[-1][0],events[-1][2])!=(other[-1][0],other[-1][2]) and (events[-1][2] is not None or other[-1][2] is not None)
                bb=other[-1][2]
                verified=bb is not None and any(int(z[4])==obj and overlap(bb,z[:4])>.3 for z in voters[other[-1][0]])
                paired[tag+'_only_verified']+=verified and not correct
                paired['actor_only_verified_vs_'+tag]+=correct and not verified
        if mode=='reopen':assert paired['full_identical_route_and_report']==600
        hc=sum(gallery.price(k,b,mode) for k in seen_headers);fc=sum(gallery.price(k,b,'full') for k in seen_grants)
        all_registered=[k for g in gallery.groups.values() for s,k in g]
        global_archive=sum((gallery.price(k,b,'full') if mode in ('reopen','full') else 0) +                           (gallery.price(k,b,mode) if mode not in ('full','detector') else 0) for k in all_registered)
        results[key]=dict(cohorts=tab,unique_headers=len(seen_headers),unique_refined=len(seen_grants),
                          once_only_bytes=hc+fc,all_registered_gallery_storage_bytes=global_archive)
        pairs[key]=paired
    output=dict(arms=results,paired=pairs,source=source,calibration=read(work/'fit.json'),
                sealed_actions_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
    out.write_text(json.dumps(output,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','trace','out'):p.add_argument(k,type=Path)
    a=p.parse_args();score(a.work,a.trace,a.out)
