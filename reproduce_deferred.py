"""Offline checks for conditional model access and early-image leakage on a v5 checkout."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parent
DEFER='deferred_receipt_model'
LEAK='preview_leakage'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')

def run(argv,folder):
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    result=subprocess.run([sys.executable,*argv],cwd=folder,env=env,check=True,text=True,stdout=subprocess.PIPE)
    return result.stdout.strip()

def safe_extract(archive,dest,expected,top,filter_signed=False):
    if digest(archive)!=expected:
        raise ValueError('Incorrect archive digest '+archive.name)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            path=Path(member.filename)
            if path.is_absolute() or '..' in path.parts or path.parts[0]!=top:
                raise ValueError('Unexpected archive path')
            if filter_signed and (len(path.parts)<4 or path.parts[2]!='signed' or path.name not in ('episode.json','cargo.png')):
                continue
            z.extract(member,dest)

def scientific_only(x):
    if isinstance(x,dict):
        return {k:scientific_only(v) for k,v in x.items() if not (k.endswith('_us') or k=='seconds' or k=='median_seconds')}
    if isinstance(x,list):return [scientific_only(v) for v in x]
    return x

def compare(x, y):
    if isinstance(x,dict) and isinstance(y,dict):
        return x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x if k!='source_result_sha256')
    if isinstance(x,list) and isinstance(y,list):
        return len(x)==len(y) and all(compare(a,b) for a,b in zip(x,y))
    if type(x) in (float,int) and type(y) in (float,int):
        return math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-11)
    return x==y

def compare_json(path, reference):
    assert compare(json.loads(path.read_bytes()),json.loads(reference.read_bytes())),path.name

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--leakage-only',action='store_true')
    p.add_argument('--full-grid',action='store_true',help='Recompute all 96 composed cases, including the three-knot regret ordering.')
    p.add_argument('--native-asset',type=Path,help='The new deferred-receipt-native-v1.zip file.')
    p.add_argument('--old-native-asset',type=Path,help='Optional original v5 live-contract-choice-native-v1.zip for 36-layout raw RGB validation.')
    a=p.parse_args()
    for row in (ROOT/'SHA256SUMS-DEFERRED').read_text().splitlines():
        expected,name=row.split('  ',1)
        if digest(ROOT/name)!=expected:raise ValueError('Study file changed '+name)
    report={}
    with tempfile.TemporaryDirectory(prefix='deferred-receipt-reproduction-') as work:
        study=Path(work)/'studies';study.mkdir()
        for name in ((LEAK,) if a.leakage_only else (LEAK,DEFER)):
            dest=study/name;dest.mkdir()
            for path in (ROOT/'studies'/name).iterdir():
                if path.is_file():shutil.copy2(path,dest/path.name)
        orig=ROOT/'studies/rgb_alias_option'
        cal=study/'rgb_alias_option';cal.mkdir()
        item=orig/'branch_statistics.json.gz'
        assert digest(item)==json.loads((orig/'public_expected.json').read_text())['input_sha256']
        values=json.loads(gzip.decompress(item.read_bytes()))
        for s in ('fit','test'):write(cal/(s+'_records.json'),values[s])
        leak=study/LEAK
        for name,output in [('analyze','results'),('audit','audit')]:
            run([name+'.py'],leak)
            compare_json(leak/(output+'.json'),ROOT/'studies'/LEAK/(output+'.json'))
        leak_data=json.loads((leak/'results.json').read_bytes())['jobs']['signed_cargo1_0.5']['priors']['0.5']
        report['preview_leakage']={'six_route_uniform_tv_minimum_even_for_oracle':leak_data['paired_oracle']['six']['threshold_common_cap'],
                                  'flagged_channel_crossover':leak_data['flagged']['crossovers']['six_masked_versus_original_side']['infimum']}
        if not a.leakage_only:
            dest=study/DEFER;official=ROOT/'studies'/DEFER
            old=study/'live_contract_choice';old.mkdir()
            shutil.copy2(ROOT/'studies/live_contract_choice/public_inputs.json.gz',old)
            pack=json.loads(gzip.decompress((old/'public_inputs.json.gz').read_bytes()))
            write(old/'test_records.json',pack['test']);write(old/'live_records.json',pack['live'])
            for script,result in [('independent','independent'),('edge_cases','edge_cases'),('query_order','query_order')]:
                run([script+'.py'],dest)
                compare_json(dest/(result+'.json'),official/(result+'.json'))
            report['deferred']=json.loads(run(['public_check.py'],dest))
            if a.full_grid:
                txt=run(['-c','import run,json;g=run.benchmark();print(json.dumps({"composed":g,"summary":run.summary(g)},default=run.finite))'],dest)
                grid=json.loads(txt);gold=json.loads((official/'results.json').read_bytes())
                for k in ['composed','summary']:assert compare(scientific_only(grid[k]),scientific_only(gold[k]))
                run(['grid_query.py'],dest)
                q=json.loads((dest/'grid_query.json').read_bytes())
                assert compare(scientific_only(q),scientific_only(json.loads((official/'grid_query.json').read_bytes())))
                report['full_grid']=scientific_only(q['summary'])
            if a.native_asset:
                src=json.loads((dest/'fresh_asset.json').read_bytes())
                safe_extract(a.native_asset.resolve(),dest,src['sha256'],'fresh_raw')
                run(['fresh_eval.py'],dest)
                assert digest(dest/'fresh_results.json')==digest(official/'fresh_results.json')
                run(['table_export.py'],dest)
                assert digest(dest/'fresh_tables.json.gz')==digest(official/'fresh_tables.json.gz')
                report['new_native_checks']=json.loads((dest/'fresh_results.json').read_bytes())['paired']
            if a.old_native_asset:
                safe_extract(a.old_native_asset.resolve(),old,'b2aafaaf42770d50ef02f1115386b6120261a5c80aed8d3e5f8c329cc0ea72ac','raw',True)
                run(['native_minimal.py'],dest)
                assert digest(dest/'native_minimal.json')==digest(official/'native_minimal.json')
                report['old_native_checks']='144 signed cargo photographs, recorded acquisition and model decisions verified'
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=='__main__':main()
