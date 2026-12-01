"""Run the upstream closed-loop policy and archived calibration head on each frozen arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

METHODS = 'coverage_gain,detector_confidence_gain,safevantage_active,safevantage_dc_full'


def main(args):
    simulator = args.repo / 'src/safevantage/procthor/evaluate_procthor.py'
    head = args.repo / 'src/analysis/procthor/evaluate_head_f1_cap.py'
    artifact = args.repo / 'results/procthor/native_232'
    final_model = artifact / 'primary/head_f1_cap_actions_8.json'
    vocab = json.loads(args.adapted.read_bytes())['vocabulary']
    assert all(set(m['categories']) == set(vocab) for m in json.loads(final_model.read_bytes())['models'].values())

    def evaluate(job):
        arm, name, paths, vocabulary = job
        out = args.work / 'evaluations' / arm / name
        out.mkdir(exist_ok=True, parents=True)
        manifest = out / 'one_scene.txt'
        manifest.write_text(''.join(str(p.resolve()) + '\n' for p in paths))
        with (out / 'log.txt').open('w') as log:
            result = subprocess.run([sys.executable,simulator,'--scene-root',args.work / arm,
                            *(['--scene-manifest',manifest] if paths else []),'--split','test','--sensor','controlled',
                            '--methods',METHODS,'--training-vocabulary',vocabulary,
                            '--outcome-model',artifact / 'ablation/fitted_outcome_model.json',
                            '--actions','8','--geodesic-budget-m','20','--common-decoder',
                            '--force-fixed-horizon','--rows',out / 'rows.jsonl',
                            '--summary',out / 'raw_summary.json'],stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            if 'RuntimeError: no complete eligible scenes found' not in (out / 'log.txt').read_text():
                result.check_returncode()
            (out / 'rows.jsonl').write_bytes(b'')
        
        return out / 'rows.jsonl'

    for arm, vocabulary in [('original',args.original),('adapted',args.adapted)]:
        complete = sorted(p.parent for p in (args.work / arm / 'test').glob('scene_*/COMPLETE.json'))
        excluded = list((args.work / arm / 'test').glob('scene_*/INELIGIBLE.json'))
        assert len(complete) + len(excluded) == 8
        jobs = [(arm,p.name,[p],vocabulary) for p in complete] or [(arm,'empty',[],vocabulary)]
        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(evaluate,jobs))
        all_rows = args.work / 'evaluations' / arm / 'rows.jsonl'
        all_rows.write_bytes(b''.join(path.read_bytes() for path in rows))
        if all_rows.stat().st_size:
            with (all_rows.parent / 'head.log').open('w') as log:
                subprocess.run([sys.executable,head,'apply','--model',final_model,'--rows',all_rows,
                                '--output-rows',all_rows.parent / 'classified.jsonl',
                                '--summary',all_rows.parent / 'classified_summary.json'],check=True,stdout=log,stderr=subprocess.STDOUT)
        print(arm, sum(1 for _ in all_rows.open()),'upstream closed-loop rollouts',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('repo','work','original','adapted'): p.add_argument(key,type=Path)
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args())
