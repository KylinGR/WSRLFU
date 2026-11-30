"""Validate matched numerical outputs and emit size- and menu-stratified counts."""
import argparse
from collections import Counter
import json
from math import inf
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def spread(values):
    ordered = sorted(values)
    return dict(min=min(values), median=median(values), p90=ordered[(9*len(ordered)-1)//10], max=max(values))


def choices(minima, budget):
    return {i for i, value in enumerate(minima) if value is not None and value <= budget}


def compare(rows, method):
    counter = dict(cases=0, minima_disagree=0, budget_cells=0, proof_budget_cells=0,
                   sets_disagree=0, missed_ids=0, extra_ids=0, actual_unsafe=0,
                   actual_safe=0, false_clear=0, extra_hold=0)
    for row in rows:
        actual = row['projected']['context']
        if actual is None:
            continue
        predicted = row[method]['minima']
        counter['cases'] += 1
        counter['minima_disagree'] += sum(a != b for a,b in zip(actual,predicted))
        for budget in row['budgets_mm']:
            a,b = choices(actual, budget),choices(predicted, budget)
            counter['budget_cells'] += 1
            counter['proof_budget_cells'] += len(actual)
            counter['sets_disagree'] += a != b
            counter['missed_ids'] += len(a-b)
            counter['extra_ids'] += len(b-a)
            counter['actual_unsafe'] += 1 in a
            counter['actual_safe'] += 1 not in a
            counter['false_clear'] += 1 in a and 1 not in b
            counter['extra_hold'] += 1 not in a and 1 in b
    return counter


def summary(rows):
    controls = Counter()
    for r in rows:
        full, projected, fixed, branch, envelope = [r[k] for k in ('full','projected','fixed','branch','envelope')]
        for name, record, cap in [('full', full, 12_000), ('projected', projected, 1_000_000)]:
            assert record['status'] in ('complete','state_cap','timeout') and record['states'] <= cap
            assert record['status'] != 'state_cap' or record['states'] == cap
            assert (record['context'] is None) == (record['status'] != 'complete')
            assert (record['fixed'] is None) == (record['status'] != 'complete')
        for name, entry in [('full', full), ('projected', projected)]:
            if entry['status'] == 'complete':
                for target, result in [('context', branch),('fixed', fixed)]:
                    check = f'{name}_vs_compiler_{target}'
                    controls[check+'_identities_checked'] += 4
                    controls[check+'_minima_disagree'] += sum(x != y for x,y in zip(entry[target], result['minima']))
                # Unconstrained proof cost cannot exceed any genuinely realizable minimum.
                controls[name+'_envelope_cost_violations'] += sum(
                    (inf if e is None else e) > (inf if t is None else t)
                    for e,t in zip(envelope['minima'], entry['context']))
        if full['status'] == projected['status'] == 'complete':
            for selector in ['context','fixed']:
                controls['full_vs_projected_'+selector+'_identities_checked'] += 4
                controls['full_vs_projected_'+selector+'_minima_disagree'] += sum(
                    a != b for a,b in zip(full[selector], projected[selector]))
    return dict(cases=len(rows), graphs=len({(r['scan_ordinal'],r['scale']) for r in rows}),
                buildings=len({r['scan_ordinal'] for r in rows}),
                vertices=spread([r['n'] for r in rows]), edges=spread([r['m'] for r in rows]),
                tracked_sites=spread([r['tracked_sites'] for r in rows]),
                original_components=spread([r['original_components'] for r in rows]),
                status={name:dict(Counter(r[name]['status'] for r in rows)) for name in ('full','projected')},
                states={name:spread([r[name]['states'] for r in rows]) for name in ('full','projected')},
                milliseconds={name:spread([1000*r[name]['seconds'] for r in rows])
                              for name in ('full','projected','branch','fixed','envelope')},
                controls=dict(controls), comparisons={method:compare(rows, method) for method in ('branch','fixed','envelope')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=HERE)
    folder=parser.parse_args().folder
    rows=[json.loads(line) for line in (folder/'rows.jsonl').read_text().splitlines()]
    run=json.loads((folder/'run.json').read_text())
    keys=[(r['scan_ordinal'],r['scale'],r['menu']) for r in rows]
    assert len(keys)==len(set(keys)) and len(rows)//2+len(run['ignored']) == 4*run['source_scans']
    assert all(set(r['budgets_mm']) == set(sorted(r['budgets_mm'])) and r['budgets_mm']==sorted(r['budgets_mm']) for r in rows)
    result={'all':summary(rows)}
    for scale in ('10','16','24','full'):
        result['scale_'+scale]=summary([r for r in rows if r['scale']==scale])
    for menu in ('distinct','overlap'):
        result['menu_'+menu]=summary([r for r in rows if r['menu']==menu])
        result['full_'+menu]=summary([r for r in rows if r['menu']==menu and r['scale']=='full'])
    p=folder/'summary.json'
    p.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    errors={k:v for k,v in result['all']['controls'].items() if k.endswith(('minima_disagree','cost_violations')) and v}
    if errors:
        raise AssertionError(errors)
    eligible_buildings = len({row["scan_ordinal"] for row in rows})
    print(f'Checked {len(rows)} cases in {eligible_buildings} eligible buildings from {run["source_scans"]} source scans.')


if __name__=='__main__':
    main()
