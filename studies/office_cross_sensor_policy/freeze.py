"""Save the pre-existing station policies before independent depth access."""
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'registered_ray_patrol'

def write(name, value):
    (ROOT/name).write_text(json.dumps(value, sort_keys=True, indent=2)+'\n')

def main():
    measurements = json.loads((PRIOR/'measurements.json').read_text())
    decoded = json.loads((PRIOR/'certificate_decisions.json').read_text())['k16_latent']
    actions = {(r['visit'],r['query']): r['actions'] for r in decoded}
    prior = json.loads((PRIOR/'depth_crosscheck.json').read_text())['cases']
    seen = {(r['visit'],r['query']) for r in prior}
    visits = [f'office1-{n}' for n in range(3,8)]
    records = {(r['visit'],r['query']):r for r in measurements if r['visit'] in visits}
    rows = []
    for (v,q), source in sorted(records.items()):
        row = dict(visit=v, query=q, prior_imager_query=(v,q) in seen, eligible=bool(source['menu']))
        rows.append(row)
        if not row['eligible']: continue
        a = actions[v,q]; menu = source['menu']; pair = [n['station'] for n in menu]; row['stations']=pair
        methods={}
        for name in ['full','paired','independent_identity','midpoint','nearer']:
            choice = int(menu[1]['range']<menu[0]['range']) if name=='nearer' else a[name]['action']
            methods[name] = dict(choice=choice, sign=menu[choice]['paid'][0],cert=a.get(name,{}).get('cert',False),reads=a.get(name,{}).get('reads',0))
        ctrl_station=methods['paired']['choice']; wrong_name=visits[(visits.index(v)+1)%len(visits)]; wrong=records[wrong_name,q]
        methods['stale'] = dict(choice=ctrl_station,sign=source['old'][0],cert=False,reads=0)
        methods['wrong_date'] = dict(choice=ctrl_station,sign=wrong['current'][0] if wrong['menu'] else 0,cert=False,reads=0)
        row.update(methods=methods,wrong_date=wrong_name,extra=bool(a['paired']['cert'] and not a['independent_identity']['cert']),mid_diff=a['paired']['action']!=a['midpoint']['action'])
    assert len(rows)==420 and sum(r['eligible'] for r in rows)==174
    assert sum(r.get('extra',False) for r in rows)==34 and sum(r.get('mid_diff',False) for r in rows)==5
    write('policies.json', rows)
    sources=[ROOT/'PROTOCOL.md',ROOT/'freeze.py',ROOT/'policies.json',PRIOR/'measurements.json',PRIOR/'certificate_decisions.json',PRIOR/'depth_crosscheck.json',PRIOR/'depth_crosscheck.py',PRIOR/'register.py',PRIOR/'source.py']
    (ROOT/'LOCK.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(ROOT.parent.parent))+'\n' for p in sources))

if __name__ == '__main__': main()
