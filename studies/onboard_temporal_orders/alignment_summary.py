"""Link newly rendered, source-localized votes to the original purchased images."""
import json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    ref=json.loads((HERE/'source_alignment.json').read_text());bank={(r['layout'],r['world'],r['kind']):r for r in ref}
    stats=Counter();weak=[];ratio=[];native_confirm=Counter();all_valid=Counter()
    for path in sorted((HERE/'test_raw').glob('*/*/*/*/mission.json')):
        row=json.loads(path.read_text());c=row['config'];local=[-1,-1];weak_local=[-1,-1]
        for j,o in enumerate(row['reads']):
            stats['purchased']+=1;pose=bank.get((c['i'],c['world'],o['kind']))
            if not pose or not o['turned']:continue
            equal=o['sha']==pose['sha'];stats['identical_reintegration_rgb']+=int(equal)
            eq_features=o['feat']==pose['feature'];stats['identical_reintegration_features']+=int(eq_features)
            s=pose['sign'];truth=c['old'] if j==0 else c['new']
            if s<0:continue
            stats['signed']+=1
            if not eq_features or s!=truth:continue
            local_votes=pose['in_vote'][s];votes=pose['votes'][s];ratio.append(local_votes/votes)
            if equal:
                native_confirm['signed_identical']+=1
                native_confirm['source_vote_at_least_20']+=int(local_votes>=20)
                if local_votes>=1:weak_local[min(j,1)]=s
                if local_votes>=20:local[min(j,1)]=s
            if local_votes<20:weak.append([c['i'],c['world'],o['kind'],s,local_votes,votes])
        if row['service'] and row['declared'] in (0,1):
            for label,signs in [('one_pixel',weak_local),('twenty_pixels',local)]:
                target=row['target'];sufficient=target in signs if row['declared']==1 else signs==[1-target,1-target]
                all_valid[row['policy']+'_'+label]+=int(sufficient)
    out=dict(reintegrated_force_return_worlds=len({(r['layout'],r['world']) for r in ref}),checks=dict(stats),exact_signed_source_counts=dict(native_confirm),per_policy_verified_supported_reports=dict(all_valid),min_fraction_of_color_votes_on_the_correct_mesh=min(ratio),unique_weak_positive_witnesses=sorted(set(map(tuple,weak))))
    (HERE/'alignment_summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
