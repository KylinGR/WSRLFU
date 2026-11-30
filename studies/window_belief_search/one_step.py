"""Direct observation information for every action, including physical side feasibility, class and registered symbols."""
from pathlib import Path
from collections import Counter,defaultdict
import json,math
H=Path(__file__).resolve().parent
def mi(pairs):
    joint=Counter();one=Counter();two=Counter()
    for a,b,w in pairs:joint[a,b]+=w;one[a]+=w;two[b]+=w
    total=sum(joint.values());return sum(v/total*math.log2(v*total/(one[a]*two[b])) for (a,b),v in joint.items())
def main():
    out={}
    for split in ('fit','test'):
        records=json.loads((H/(split+'_records.json')).read_bytes());groups=defaultdict(list)
        for tree in records:
            r=tree['pass'];groups[r['lead'],r['front']].append(tree)
        for p in (.875,.5):
            for h,rows in sorted(groups.items()):
                values={}
                for a in ('side','pass','wait','descend'):
                    data=[]
                    for tr in rows:
                        r=tr['s_pass'] if a=='side' else tr[a];o=r['side'] if a=='side' else r['obs'];original=tr['s_wait']
                        # Feasibility is defined by independent paid final source, never delivered to the side policy.
                        feasible=int(original['ok'] and original['source'] and original['obs']==original['t'])
                        data.append((o,r['t'],r['i'],(p if r['t'] else 1-p),feasible))
                    values[a]={'class_bits':mi([(t,o,w) for o,t,i,w,b in data]),'class_layout_bits':mi([((t,i),o,w) for o,t,i,w,b in data]),
                            'later_side_wait_grounding_bits':mi([(b,o,w) for o,t,i,w,b in data])}
                out[f'{split}/{p}/{h[0]}/{h[1]}']=values
    (H/'one_step.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
