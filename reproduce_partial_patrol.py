"""Rebuild the field-specific commitments and the learned multi-visit patrol from original ObChange surveys."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from reproduce_hsr_read_write import source as upstream_obchange

HERE=Path(__file__).resolve().parent
STUDIES=HERE/'studies'


def execute(program,*args):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    subprocess.run([sys.executable,str(program),*map(str,args)],check=True,env=env)


def identical(study,out,names):
    hashes={}
    for n in names:
        received=(out/n).read_bytes()
        if received!=(study/n).read_bytes():raise ValueError(f'Different native aggregate: {study.name}/{n}')
        hashes[n]=sha256(received).hexdigest()
    return hashes


def fields(out,source,visual,prior,raw,witness,timing):
    study=STUDIES/'hsr_partial_commitments'
    out.mkdir()
    trace=out/'trace.json.gz'
    execute(study/'acquire.py',source,visual,prior,trace)
    execute(study/'evaluate.py',raw,visual,trace,witness,out/'results.json',out/'examples.json')
    execute(study/'cold.py',raw,visual,prior,witness,out/'cold_results.json',out/'cold_examples.json')
    execute(study/'validate_bounds.py',out/'bound_verification.json')
    execute(study/'unique_dates.py',trace,out/'unique_dates.json')
    execute(study/'timing_source_bytes.py',trace,raw,out/'timing_native_bytes.json')
    execute(study/'verify_timing.py',study/'timing_raw.json',study/'timing_results.json',out/'timing_verification.json')
    execute(study/'physical_endpoints.py',raw,visual,prior,trace,witness,out/'physical_results.json',out/'physical_pairs.json')
    execute(study/'integer_witness.py',raw,visual,prior,out/'physical_pairs.json',out/'integer_physical_results.json',out/'integer_physical_pairs.json')
    execute(study/'verify_integer.py',raw,visual,prior,out/'integer_physical_pairs.json',out/'integer_rgb_verification.json')
    names=('results.json','cold_results.json','bound_verification.json','unique_dates.json','timing_native_bytes.json',
           'timing_verification.json','physical_results.json','integer_physical_results.json','integer_rgb_verification.json')
    results=identical(study,out,names)
    if timing:
        execute(study/'benchmark.py',source,visual,trace,out/'timing_raw_local.json',out/'timing_summary_local.json')
        execute(study/'verify_timing.py',out/'timing_raw_local.json',out/'timing_summary_local.json',out/'timing_verification_local.json')
        results['timing_remeasured_on_this_host']=True
    return results


def learned(out,source,visual,encoded):
    study=STUDIES/'hsr_learned_patrol'
    out.mkdir()
    split=out/'features';trace=out/'traces.json.gz'
    geometry=visual/'current_geometry'
    execute(study/'prepare.py',visual,encoded,split)
    execute(study/'replay_learned.py','collect',source,visual,geometry,split,trace)
    execute(study/'replay_learned.py','score',visual,trace,out/'results.json')
    execute(study/'verify.py',source,visual,geometry,split,trace,out/'verification.json')
    return identical(study,out,('results.json','verification.json'))


def controls(out,source,visual,prior,quantized):
    out.mkdir()
    results={}
    for name,script,extension in (('hsr_limited_refinements','run.py',[quantized]),('hsr_tight_cells','evaluate.py',[])):
        study=STUDIES/name
        path=out/name;path.mkdir()
        execute(study/script,source,visual,visual/'current_geometry',prior,*extension,path/'results.json')
        results[name]=identical(study,path,['results.json'])
    return results


def main(a):
    work=a.work.resolve();work.mkdir(exist_ok=True,parents=True)
    if any(work.iterdir()):raise ValueError('Choose an empty work directory')
    v10=a.v10_work.resolve() if a.v10_work else work/'v10'
    if not a.v10_work:
        mode='both' if a.mode=='all' else ('learned' if a.mode=='learned' else 'memory')
        flags=[]
        for key in ('encoder_python','dino_weights','v9_hsr_work','obchange_zip'):
            value=getattr(a,key)
            if value:flags.extend(['--'+key.replace('_','-'),value])
        execute(HERE/'reproduce_appearance_memory.py',mode,'--work',v10,'--cache',a.cache,*flags)
    v9=a.v9_hsr_work.resolve() if a.v9_hsr_work else v10/'hsr-source'
    source=v9/'closed';visual=v9/'visual';prior=source/'traces.json.gz'
    registered=json.loads((v9/'verification.json').read_bytes())
    if sha256(prior.read_bytes()).hexdigest()!=registered['closed_loop_trace_sha256']:raise ValueError('Different source HSR trace')
    results={}
    if a.mode in ('fields','all'):
        cache=a.cache/'hsr';cache.mkdir(exist_ok=True,parents=True)
        archive=upstream_obchange(cache,a.obchange_zip)
        results['fields']=fields(work/'fields',source,visual,prior,archive,v10/'appearance'/'wire_witnesses.gz',a.remeasure_host)
    if a.mode in ('learned','all'):
        results['learned']=learned(work/'learned',source,visual,v10/'pretrained'/'features')
    if a.mode in ('controls','all'):
        results['controls']=controls(work/'controls',source,visual,prior,v10/'appearance'/'quantized.json.gz')
    (work/'verification.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
    print('All requested partial-commitment studies reproduced.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('fields','learned','controls','all'))
    p.add_argument('--work',type=Path,required=True);p.add_argument('--v10-work',type=Path)
    p.add_argument('--v9-hsr-work',type=Path);p.add_argument('--obchange-zip',type=Path)
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'wsrlfu-v10')
    p.add_argument('--dino-weights',type=Path);p.add_argument('--encoder-python')
    p.add_argument('--remeasure-host',action='store_true')
    if sys.flags.optimize:p.error('Verification requires Python assertions')
    main(p.parse_args())
