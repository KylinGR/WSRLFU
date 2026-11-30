"""Describe the actually sampled branch support and selection bias, separately from held-out performance."""
from pathlib import Path
from collections import Counter,defaultdict
import json
H=Path(__file__).resolve().parent
def stat(rows):
    n=len(rows)
    if not n:return None
    good=sum(r['ok'] and r['obs']>=0 and r['obs']==r['witness'] for r in rows)
    return dict(n=n,qualified=good,qualified_fraction=good/n,mean_postdecision_seconds=sum(z['seconds'] for z in rows)/n)
def main():
    out={}
    for arm in ('logged','full'):
        rows=json.loads((H/(arm+'_observations.json')).read_bytes())
        side=[r for r in rows if r['path'].startswith('s_')];p={s:sum(z['side']==s for z in side)/len(side) for s in sorted({z['side'] for z in side})}
        tab={};analysis={}
        for name in ('pass','wait','descend','s_pass','s_wait','s_descend'):
            buf=[z for z in rows if z['path']==name];raw=stat(buf)
            if name.startswith('s_'):
                levels={s:stat([x for x in buf if x['side']==s]) for s in p}
                standard=sum(p[s]*levels[s]['qualified_fraction'] for s in p)
                analysis[name]=dict(raw=raw['qualified_fraction'],cue_standardized=standard,
                                    threshold_does_not_use_ground_truth=True)
                tab[name]=dict(pooled=raw,by_paid_side_symbol=levels)
            else:tab[name]=dict(pooled=raw)
        out[arm]=dict(empirical_paid_side_mix=p,receipt_table=tab,diagnostic_estimates=analysis)
    (H/'training_evidence.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out['logged']['diagnostic_estimates']))
if __name__=='__main__':main()
