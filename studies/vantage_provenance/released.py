"""Recalculate independent head-to-head comparisons from author-released paired scene counts."""
from collections import defaultdict
from pathlib import Path
import argparse,csv,hashlib,json

def measure(rows):
    total=lambda field:sum(float(row[field]) for row in rows)
    n=total('episodes')
    yy=total('pred_yes_truth_yes');nn=total('pred_no_truth_no');yn=total('pred_yes_truth_no');ny=total('pred_no_truth_yes');a=yy+nn+yn+ny
    # The authors grade a wait on a positive or negative trial as a false negative for its own class.
    fy=2*yy/(2*yy+yn+ny+total('pred_wait_truth_yes'))
    fn=2*nn/(2*nn+yn+ny+total('pred_wait_truth_no'))
    return dict(episodes=int(n),answer_rate=a/n,answered_accuracy=(yy+nn)/a,mean_geodesic_m=total('travel_m_sum')/n,mean_risk=total('risk_sum')/n,macro_f1=(fy+fn)/2)
def run(a):
    root=a.repo/'results/procthor/native_232/primary'
    file=root/'paired_scene_metrics.csv'; groups=defaultdict(list)
    with file.open() as f:
        for row in csv.DictReader(f):groups[(int(row['action_budget']),row['method'])].append(row)
    results={}
    for (budget,method),rows in groups.items():
        m=measure(rows);assert len(rows)==len({r['scene_group_id'] for r in rows})==232 and m['episodes']==7424
        reference=json.loads((root/f'summary_actions_{budget}.json').read_bytes())['methods'][method]
        for key in m:
            assert abs(m[key]-reference[key])<1e-9,(budget,method,key,m[key],reference[key])
        results[f'{budget}/{method}']=m
    a.out.write_text(json.dumps(dict(source_commit='9f508a1f6c360a0f5f7b00bc5abbb30492954e13',source_table_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),conditions=results),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('out',type=Path);run(p.parse_args())
