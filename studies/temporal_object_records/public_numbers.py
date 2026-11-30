"""Rebuild lookup charges and semantic signing outcomes from anonymous frequency counts."""
from collections import Counter
from pathlib import Path
import argparse,gzip,json
BASE=Path(__file__).resolve().parent
RULES={'persist':(1,1),'appear':(-1,1),'disappear':(1,-1)}
STRICT={'early','late','fit_prior','fit_old_rgb','fit_both_rgb','full'}
def answer(a,b,req):
    if (a!=0 and a!=req[0]) or (b!=0 and b!=req[1]):return -1
    return 1 if (a,b)==req else 0

def encode(jobs):
    frequencies=Counter()
    for r in jobs:
        states=[x['state'] for x in r['reference']]
        for tag,(out,reads,rgb) in r['events'].items():
            c,price,method=tag.split('/');mask=sum(1<<i for i in reads);preview=sum(1<<i for i in rgb)
            frequencies[(c,int(price),method,states[0],states[1],mask,preview,out)]+=1
    return [[*k,v] for k,v in sorted(frequencies.items())]

def summarize(table):
    results={}
    for c,price,method,a,b,read,rgb,out,n in table:
        ref=answer(a,b,RULES[c]);bucket='withheld' if not out else 'unverified' if not ref else 'correct' if ref==out else 'contradicted'
        row=results.setdefault(str(price),{}).setdefault(method,Counter());row[bucket]+=n;row['jobs']+=n
        row['old_reads']+=bool(read&1)*n;row['current_reads']+=bool(read&2)*n
        row['signed_row_charge']+=(bool(read&1)+price*bool(read&2))*n
        row['current_rgb_previews']+=bool(rgb&2)*n
        row['settled_without_current_target_read']+=(bool(out) and not read&2)*n
        if method in STRICT:
            conditioned={answer(x,y,RULES[c]) for x in (-1,0,1) for y in (-1,0,1) if (not read&1 or x==a) and (not read&2 or y==b)}
            assert conditioned=={out},(c,method,a,b,read,out)
    # The two first-order baselines define uniform randomization and the clairvoyant read minimum.
    for price,methods in results.items():
        e,l=methods['early'],methods['late'];methods['uniform']={k:(e[k]+l[k])/2 for k in e.keys()|l.keys()}
        # Oracle service is identical by the proof check; cost is computed using the table of physical signs, not action choices.
        oracle=Counter({k:v for k,v in methods['full'].items() if k not in ('current_reads','old_reads','signed_row_charge','settled_without_current_target_read')})
        for c,p,method,a,b,_,_,out,n in table:
            if method!='full' or str(p)!=price:continue
            req=RULES[c];choices=[(1 if a==-req[0] else 1+p,1,0 if a==-req[0] else 1),(p if b==-req[1] else 1+p,0 if b==-req[1] else 1,1)]
            cost,old,new=choices[0] if choices[0][0]<=choices[1][0] else choices[1];oracle['signed_row_charge']+=cost*n;oracle['old_reads']+=old*n;oracle['current_reads']+=new*n;oracle['settled_without_current_target_read']+=(bool(out) and not new)*n
        methods['oracle']=oracle
    return results

def census(jobs):
    transitions={}
    warm={}
    for r in jobs:
        for field in ('state','loose','tight'):
            pair=tuple(x[field] for x in r['reference'])
            cat=transitions.setdefault(field,{}).setdefault(r['target'],Counter())
            cat[str(pair)]+=1
        for event,(answer,reads,rgb) in r['events'].items():
            _,price,method=event.split('/')
            seen=warm.setdefault((price,method),[set(),set()])
            for side in reads:
                key=tuple(r['sources'][side]);seen[0].add(key);seen[1].add((key,r['target']))
    return {'categories':transitions,'warm_counts':{p+'/'+m:[len(v[0]),len(v[1])] for (p,m),v in warm.items()}}
def main():
    p=argparse.ArgumentParser();p.add_argument('--export-from',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    table=BASE/'frequency_counts.json.gz'
    if a.export_from:
        r=json.loads(gzip.decompress(a.export_from.read_bytes()))
        c={k:census(jobs) for k,jobs in r['panels'].items()};(BASE/'cohort_counts.json').write_text(json.dumps(c,indent=2,sort_keys=True)+'\n')
        v={k:encode(jobs) for k,jobs in r['panels'].items()};payload=json.dumps(v,separators=(',',':'),sort_keys=True).encode()
        with table.open('wb') as stream:
            with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0,filename='') as g:g.write(payload)
    v=json.loads(gzip.decompress(table.read_bytes()));r={k:summarize(rows) for k,rows in v.items()}
    c=json.loads((BASE/'cohort_counts.json').read_text())
    for panel,report in r.items():
        cats=c[panel]['categories']['state'];support=sum(sum(v.values()) for v in cats.values())
        assert 3*support==report['1']['full']['jobs']
        for method in STRICT:
            masks,entries=c[panel]['warm_counts']['1/'+method]
            assert entries==2*support and masks*len(cats)==entries
    out={'panels':r,'anonymous_category_counts':c,'aggregate_rows':{p:len(t) for p,t in v.items()}}
    if a.output:a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    for panel in sorted(r):
        p=r[panel]['1'];print(panel,p['full']['jobs'],p['full']['correct'],p['full']['withheld'],p['fit_prior']['signed_row_charge'],p['fit_old_rgb']['signed_row_charge'],p['rgb_only']['contradicted'])
if __name__=='__main__':main()
