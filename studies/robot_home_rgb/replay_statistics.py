"""Refit original policy tables and score both experiments from categorical sufficient statistics."""
import json
from pathlib import Path
import numpy as np

import policy
import front
import score

HERE = Path(__file__).resolve().parent
SCORE_LEVELS = (0, .05, .25, .50, .75, .90)


def records(split):
    raw = [json.loads(l) for l in (HERE / (split+'_statistics.jsonl')).read_text().splitlines()]
    rows = []
    for i, row in enumerate(raw):
        if set(row) != {'house','session','score_bin','packet_truth','match30','match50'}:
            raise ValueError('Unexpected sufficient-statistics input fields')
        if any(len(row[k]) != 4 for k in ('score_bin','match30','match50')):
            raise ValueError('A four-camera packet is required')
        views = [{'score': SCORE_LEVELS[j]} for j in row['score_bin']]
        rows.append(dict(home=f"H{row['house']}",recording=f"S{row['session']:04d}",block=i,
                         views=views,truth=row['packet_truth'],match30=row['match30'],match50=row['match50']))
    return rows


def classified_field(row,cut=.30):
    if cut not in (.3,.5):
        raise ValueError('The released statistics support only the two registered IoU criteria')
    return row['truth'], row['match30' if cut==.3 else 'match50']


def evaluate(rows,policies):
    out={}
    for name,rule in policies.items():
        detail=[]
        for row in rows:
            if name=='threshold':
                action,trail=policy.threshold_run(row,rule['order'],rule['threshold'])
            elif 'table' in rule:
                action,trail=policy.execute(row,rule['table'])
            else:
                action,trail=policy.UNKNOWN,[]
            detail.append(dict(home=row['home'],action=action,path=trail,truth=row['truth'],
                               status=policy.outcome(row,action,trail),strict_status=policy.outcome(row,action,trail,.5)))
        homes=sorted(set(r['home'] for r in rows))
        out[name]={'pooled':score.section(rows,detail),
                   'by_home':{h:score.section(rows,[r for r in detail if r['home']==h]) for h in homes}}
    return out


def equal_records(observed,expected):
    if isinstance(expected,dict):
        if observed.keys()!=expected.keys():
            raise AssertionError('Result keys differ')
        for key in expected: equal_records(observed[key],expected[key])
    elif isinstance(expected,float): np.testing.assert_allclose(observed,expected,atol=1e-12,rtol=1e-12)
    elif observed!=expected: raise AssertionError((observed,expected))


def main():
    train=records('train'); test=records('test')
    # The frozen planner only uses the packet truth, registered overlap booleans and five score cuts.
    # Choose the bottom of each score bin. This preserves every registered comparison, including exact equality.
    policy.TRAIN=sorted({r['home'] for r in train})
    policy.field_summary=classified_field
    anonymous=HERE/'training_input.jsonl'
    anonymous.write_text(''.join(json.dumps(r)+'\n' for r in train))
    policy.fit(anonymous)
    front.fit(anonymous)
    fitted={'optional':json.loads((HERE/'fit.json').read_text())['policies'],
            'front':json.loads((HERE/'front_fit.json').read_text())}
    expected=json.loads((HERE/'expected_statistics.json').read_text())
    equal_records(fitted,expected['fitted'])
    fitted['optional']['unknown']={}
    scored={k:evaluate(test,policies) for k,policies in fitted.items()}
    scored=json.loads(json.dumps(scored))
    equal_records(scored,expected['scored'])
    print(f"Robot@Home: {len(train)} training and {len(test)} test packets. "
          f"All {sum(len(v) for v in scored.values())} pooled and per-home policy tables matched.")


if __name__=='__main__':
    main()
