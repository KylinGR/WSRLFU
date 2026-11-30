"""Recompute the local model and camera/range studies in a private temporary directory."""
import argparse,gzip,hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def execute(folder,name,*args):
    subprocess.run([sys.executable,name,*map(str,args)],cwd=folder,check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
def restore_door(study,assets):
    for spec in read(study/'native_assets.json'):
        source=assets/spec['name']
        assert digest(source)==spec['sha256'] and source.stat().st_size==spec['bytes']
        with zipfile.ZipFile(source) as arc:
            assert len(arc.infolist())==spec['files']
            for item in arc.infolist():
                rel=Path(item.filename)
                if rel.is_absolute() or '..' in rel.parts or rel.parts[0] not in ('fit_native','test_native','online_native'):
                    raise ValueError(item.filename)
                dst=study/rel;dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open('xb') as f,arc.open(item) as src:shutil.copyfileobj(src,f)
    execute(study,'audit_sources.py','--workers',4)
    assert read(study/'source_audit.json')==read(ROOT/'studies/door_probe_patrol/source_audit.json')
    execute(study,'audit_live_public.py')

def main():
    p=argparse.ArgumentParser();p.add_argument('--native-assets',type=Path);p.add_argument('--search',action='store_true',help='rerun the 192 stochastic solver runs');a=p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td)/'studies';temp.mkdir()
        for name in ('deferred_fact_queries','door_probe_patrol','dispatch_mix_value','value_search_controls'):
            shutil.copytree(ROOT/'studies'/name,temp/name,ignore=shutil.ignore_patterns('__pycache__','*_native'))
        tree=temp/'door_probe_patrol';execute(tree,'replay.py')
        theorem=temp/'deferred_fact_queries';execute(theorem,'check.py');assert digest(theorem/'exact.json')==digest(ROOT/'studies/deferred_fact_queries/exact.json')
        old=ROOT/'studies';order=temp/'live_contract_choice';order.mkdir()
        d=json.loads(gzip.decompress((old/'live_contract_choice/public_inputs.json.gz').read_bytes()))
        (order/'test_records.json').write_text(json.dumps(d['test']))
        shutil.copy(old/'live_contract_choice/independent.json',order)
        for name in ('rgb_alias_option','window_belief_search'):
            (temp/name).mkdir();shutil.copy(old/name/'fit_records.json',temp/name)
        prices=temp/'dispatch_mix_value'
        for name in ('analyze.py','frontier.py','prices.py'):execute(prices,name)
        for name in ('results.json','exact_training_frontier.json','price_grid.json'):assert read(prices/name)==read(old/'dispatch_mix_value'/name)
        search=temp/'value_search_controls'
        record=read(search/'results.json');assert len(record['complete_runs'])==192
        if a.search:
            wide=temp/'window_image_confirmation';wide.mkdir()
            data=gzip.decompress((old/'window_image_confirmation/public/records.json.gz').read_bytes())
            # This table's original file digest is preserved by the released gzip.
            (wide/'records.json').write_bytes(data)
            shutil.copy(old/'window_image_confirmation/results.json',wide)
            execute(search,'experiment.py','test','--workers',6)
            replay=read(search/'results.json')
            for d,r in zip(replay['complete_runs'],record['complete_runs']):
                for k in ('loss','elapsed','counts','roots','transition_samples','expanded_nodes','mode','kappa','budget','run','contract'):assert d[k]==r[k],(k,d[k],r[k])
        if a.native_assets:restore_door(tree,a.native_assets.resolve())
        print('Unfinished-world-model numerical data verified.')
if __name__=='__main__':main()
