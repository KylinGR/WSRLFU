"""Verify all geometric witness counts and the natural-return denominators offline."""
from collections import Counter
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parent
def main():
    lock=json.loads((P/'freeze.json').read_text())
    for name,digest in lock['hashes'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest
    r=json.loads((P/'registry.json').read_text());assert len(r['spot_indoor_stairs']['events'])==2
    assert r['spot_indoor_stairwell']['events'][0]['low'] is None and not r['spot_indoor_building_loop']['events']
    for receipts,filename in [('receipts.json','results.json'),('start_receipts.json','start_sensitivity.json')]:
        doc=json.loads((P/receipts).read_text());ans=json.loads((P/filename).read_text());seen={}
        for stage,rows in doc['probes'].items():
            seen[stage]=[1 if x['hits']>=3 else (0 if x['hits']==0 and x['through']>=3 else -1) for x in rows]
            assert seen[stage]==[x['value'] for x in rows]
        truth={i:u for i,(u,v) in enumerate(zip(seen['ref1'],seen['ref2'])) if u>=0 and u==v}
        assert len(truth)==ans['labels']
        for s in ans['outcomes']:
            calc=Counter('agree' if seen[s][j]==v else 'unknown' if seen[s][j]<0 else 'disagree' for j,v in truth.items())
            assert all(calc[k]==n for k,n in ans['outcomes'][s].items())
        for i,row in enumerate(ans['cycles'],1):
            lost=[j for j,v in truth.items() if seen['early'][j]==v and seen[f'upper{i}'][j]<0]
            assert len(lost)==row['early_agreed_upper_unknown']
            assert sum(seen[f'return{i}'][j]==truth[j] for j in lost)==row['restored']
            assert sum(seen[f'return{i}'][j]<0 for j in lost)==row['still_unknown']
            assert len(lost)-row['restored']-row['still_unknown']==row['different']
    manifest=json.loads((P/'end_raw_manifest.json').read_text())
    assert len(manifest['rows'])==7
    errors=[abs(v['pose_us']-v['lidar_e']) for v in manifest['rows']]
    assert max(errors)<2000
    print('verified 3 pose-screen records, 7 native pose-matched sweeps, 36 fixed probes and both natural stair returns')
if __name__=='__main__':main()
