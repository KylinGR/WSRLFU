"""Rebuild release aggregates from researcher-owned or author-hosted source records."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from urllib.request import Request,urlopen
from urllib.error import URLError

from retained_results import SUMMARY_FILES,aggregate,read,save

ROOT=Path(__file__).resolve().parent
ST=ROOT/'studies'
WEIGHT_SHA='eea777101017f8c39f98eca15289504d637631580aa0f14cfaa0a80dfc4c0245'
WEIGHT_URL='https://drive.usercontent.google.com/download?id=1EfgheF2GyoyHvwWrngsKoNRxhmZtfyDw&export=download&confirm=t'


def execute(python, script,*arguments):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    subprocess.run([str(python),str(script),*map(str,arguments)],cwd=ROOT,env=env,check=True)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def weights(path,cache):
    path=path or cache/'savedweights_pretrained_faster_rcnn_drqn.tar.gz'
    if not path.exists():
        with (cache/'checkpoint-download.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not path.exists():download_weights(path)
    if digest(path)!=WEIGHT_SHA:raise ValueError('Author checkpoint hash differs')
    return path


def download_weights(path):
    size=959132376
    temp=path.with_suffix(path.suffix+'.download')
    offset=temp.stat().st_size if temp.exists() else 0
    with temp.open('ab') as f:
        while offset<size:
            end=min(size,offset+8*1024**2)-1
            req=Request(WEIGHT_URL+'&start='+str(offset),headers={'Range':f'bytes={offset}-{end}'})
            for attempt in range(5):
                try:
                    with urlopen(req,timeout=75) as resp:
                        if resp.status!=206 or resp.headers.get('Content-Range')!=f'bytes {offset}-{end}/{size}':
                            raise ValueError('Could not obtain the publisher range. Supply the intact checkpoint with --weights-archive.')
                        b=resp.read()
                    if len(b)!=end-offset+1:raise OSError('Incomplete source range')
                    break
                except (URLError,OSError):
                    if attempt==4:raise
                    time.sleep(1+attempt)
            f.write(b);offset+=len(b)
    if digest(temp)!=WEIGHT_SHA:raise ValueError('Author checkpoint hash differs')
    temp.replace(path)



def restore(source,out,select):
    out.mkdir(parents=True,exist_ok=True)
    selected=0
    with tarfile.open(source,'r|gz') as archive:
        for member in archive:
            parts=Path(member.name).parts
            if member.isfile() and parts and '..' not in parts and not Path(member.name).is_absolute() and select(parts):
                target=out.joinpath(*parts)
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst)
                selected+=1
    if not selected:raise ValueError('No expected members recovered from '+str(source))


def avd_assets(a):
    p=ST/'avd_learned_search'/'reproduce.py'
    spec=importlib.util.spec_from_file_location('avd_release_inputs',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.sources(a.cache,a.avd_archive,a.schmid_repo)


def recurrent(a,out):
    sc=ST/'avd_recurrent_history'
    archive,repo=avd_assets(a);checkpoint=weights(a.weights_archive,a.cache)
    restore(checkpoint,out/'checkpoint',lambda names:names[-1].startswith('network-dqn-315000.') and len(names)==2)
    ck=next((out/'checkpoint').rglob('*.index')).with_suffix('')
    rooms={'Home_010_1','Home_015_1'}
    def wanted(parts):
        if len(parts)<3 or parts[1] not in rooms:return False
        return (len(parts)==3 and parts[-1] in {'annotations_new.json','image_structs.mat','present_instance_names.txt'} or
                parts[2]=='bottleneck' or len(parts)>=5 and parts[2:4]==('cropped_object_proposals_faster_rcnn_bottlenecks','0'))
    restore(archive,out/'source',wanted)
    data=out/'source'/'ActiveVisionDataset';tf=a.tf_python;pt=a.torch_python
    arr=out/'main.npz';scores=out/'scores';scores.mkdir()
    execute(tf,sc/'export_weights.py',ck,arr)
    execute(pt,sc/'replay.py',data,arr,scores)
    shutil.copyfile(scores/'results.json',out/'results.json')
    rows=scores/'rows.json';examples=out/'semantic_examples.json';sealed=out/'official_routes.json.gz';wide=out/'official_wide.json.gz';details=out/'official_jobs.json.gz'
    execute(sys.executable,sc/'semantics.py',data,rows,out/'semantic_results.json',examples)
    execute(pt,sc/'continuation.py',data,arr,out/'continuation_results.json',out/'continuations.json')
    execute(pt,sc/'information.py',data,arr,out/'information_results.json',out/'information_traces.json')
    execute(sys.executable,sc/'verify_information.py',out/'information_traces.json',out/'information_results.json',out/'information_verification.json')
    execute(sys.executable,sc/'odometry_control.py',data,rows,out/'odometry_results.json')
    execute(pt,sc/'official_jobs.py','collect',repo,data,arr,sealed)
    execute(pt,sc/'official_jobs.py','audit',repo,data,arr,sealed,'--out',out/'official_results.json','--details',details)
    execute(tf,sc/'check_official.py',repo,data,sealed,details,out/'official_verification.json')
    execute(pt,sc/'official_jobs.py','collect',repo,data,arr,wide,'--all-directions')
    execute(sys.executable,sc/'ego_control.py',sealed,wide,details,out/'ego_controls.json')
    execute(tf,sc/'graph_check.py',repo,data,ck.parent,out/'native_graph_verification.json','--torch-rows',rows)
    execute(tf,sc/'graph_long_check.py',repo,data,ck.parent,sealed,details,out/'graph_long_verification.json')
    execute(sys.executable,sc/'figures/make_witness.py',data,data/'Home_010_1/image_structs.mat',rows,examples,out/'figures')
    suffix=ST/'avd_sensorimotor_suffix';extra=out/'sensorimotor';extra.mkdir()
    paths=extra/'routes.json.gz'
    execute(pt,suffix/'collect.py',data,arr,paths)
    execute(sys.executable,suffix/'score.py',paths,data,data,repo,extra/'results.json',extra/'witnesses.json')
    execute(tf,suffix/'verify.py',data,repo,ck.parent,paths,extra/'results.json',extra/'verification.json')
    later=ST/'avd_later_question'/'later.py';future=out/'later';future.mkdir()
    execute(sys.executable,later,'collect',data,sealed,future/'arrivals.json.gz')
    execute(sys.executable,later,'score',data,future/'arrivals.json.gz',future/'results.json')
    return {'avd_recurrent_history':out,'avd_sensorimotor_suffix':extra,'avd_later_question':future}


def house(a,out):
    sc=ST/'avd_house_calibration';prior=a.avd_v11_work;source=a.avd_v11_source
    if not prior:
        archive,repo=avd_assets(a);prior=out/'v11'
        execute(sys.executable,ST/'avd_learned_search/reproduce.py','--work',prior,'--archive',archive,'--repo',repo)
    source=source or prior/'source'
    execute(sys.executable,sc/'study.py','actors',prior,out)
    execute(sys.executable,sc/'study.py','consumers',prior,out)
    execute(sys.executable,sc/'score.py',prior,source,out,out/'results.json')
    execute(sys.executable,sc/'branches.py','execute',prior,out)
    execute(sys.executable,sc/'branches.py','score',prior,out,'--source',source,'--result',out/'branch_results.json')
    execute(sys.executable,sc/'verify.py',prior,source,out,out/'results.json',out/'verification.json','--branches',out/'branch_results.json')
    return {'avd_house_calibration':out}


def hsr(a,out):
    from reproduce_hsr_read_write import source as original
    raw=original(a.cache,a.obchange_zip)
    learn=a.hsr_learned
    if not learn:
        path=out/'v11';flags=['--cache',a.cache,'--obchange-zip',raw,'--encoder-python',a.torch_python]
        if a.dino_weights:flags+=['--dino-weights',a.dino_weights]
        execute(sys.executable,ROOT/'reproduce_partial_patrol.py','learned','--work',path,*flags)
        learn=path/'learned';v9=path/'v10'/'hsr-source'
    else:v9=None
    if not v9 and (a.hsr_closed is None or a.hsr_visual is None):raise ValueError('Cached --hsr-learned also requires --hsr-closed and --hsr-visual')
    closed=a.hsr_closed or v9/'closed';visual=a.hsr_visual or v9/'visual'
    trace=learn/'traces.json.gz';prep=learn/'features';geom=visual/'current_geometry'
    sc=ST/'hsr_signed_error_propagation'
    primary=out/'registered.json.gz';all_modes=out/'all.json.gz';cases=out/'cases.json'
    execute(sys.executable,sc/'acquire.py',closed,visual,geom,prep,trace,primary)
    execute(sys.executable,sc/'components.py',closed,visual,geom,prep,primary,all_modes)
    execute(sys.executable,sc/'evaluate.py',trace,all_modes,raw,visual,out/'results.json',cases)
    execute(sys.executable,sc/'crosscheck.py',trace,visual,out/'crosscheck.json','--gates',all_modes,'--results',out/'results.json')
    execute(sys.executable,sc/'guard.py',closed,visual,geom,prep,all_modes,out/'access_verification.json')
    fig=out/'figures';fig.mkdir();execute(sys.executable,sc/'figure.py',raw,cases,fig/'hsr-write',fig/'verification.json')
    natural=out/'natural';natural.mkdir();ns=ST/'hsr_natural_template_pairs'
    execute(sys.executable,ns/'screen.py',trace,all_modes,natural/'cells.json')
    execute(sys.executable,ns/'evaluate.py',closed,visual,geom,prep,natural/'cells.json',trace,natural/'pairs.json')
    groups=read(natural/'cells.json');pairs=read(natural/'pairs.json')
    save(natural/'results.json',dict(named_source_date_surfaces=groups['distinct_dated_named_supports'],room_counts=groups['rooms'],counts=pairs['counts']))
    return {'hsr_signed_error_propagation':out,'hsr_natural_template_pairs':natural}


def transfer(a,out):
    sc=ST/'avd_recurrent_transfer'
    archive,repo=avd_assets(a)
    if a.recurrent_prepared:
        ck=next((a.recurrent_prepared/'checkpoint').rglob('*.index')).with_suffix('')
        arr=a.recurrent_prepared/'main.npz'
        if digest(Path(str(ck)+'.data-00000-of-00001'))!='2203bea96d0b74e31953dbfe70ba67c0310841ab5b44394b7c0e4835f7eeb3cd':raise ValueError('Native checkpoint mismatch')
    else:
        checkpoint=weights(a.weights_archive,a.cache)
        restore(checkpoint,out/'checkpoint',lambda names:names[-1].startswith('network-dqn-315000.') and len(names)==2)
        ck=next((out/'checkpoint').rglob('*.index')).with_suffix('')
        arr=out/'main.npz'
        execute(a.tf_python,ST/'avd_recurrent_history/export_weights.py',ck,arr)
    data=a.transfer_source
    if not data:
        execute(sys.executable,sc/'prepare.py',archive,out/'native');data=out/'native/ActiveVisionDataset'
    actor=out/'actor';traces=out/'traces';unmasked=out/'unmasked';jobs=out/'jobs.json.gz';geo=out/'geometry.json'
    execute(sys.executable,sc/'mask_labels.py',data,actor)
    execute(a.torch_python,sc/'collect.py',repo,actor,arr,traces)
    execute(a.torch_python,sc/'collect.py',repo,data,arr,unmasked)
    execute(sys.executable,sc/'score.py',repo,data,traces,out/'results.json',jobs)
    execute(sys.executable,sc/'positions.py',data,traces,geo)
    execute(a.tf_python,sc/'native_graph.py',repo,data,ck.parent,traces,jobs,geo,out/'witness-check.json',out/'native_graph_verification.json')
    execute(sys.executable,sc/'verify_driver.py',repo,data,traces,jobs,out/'native_driver_verification.json','--second-traces',unmasked)
    execute(sys.executable,sc/'pose_summary.py',geo,out/'witness-check.json',out/'pose_summary.json')
    execute(sys.executable,sc/'figures/make_witness.py',geo,out/'witness-check.json',out/'figures')
    verified_cases=out/'semantic_success.json'
    execute(sys.executable,sc/'semantic_success.py',repo,data,traces,jobs,out/'results.json',verified_cases)
    execute(a.tf_python,sc/'semantic_success_graph.py',repo,data,ck.parent,traces,verified_cases,out/'semantic_success_graph.json')
    return {'avd_recurrent_transfer':out}


def deferral(a,out):
    sc=ST/'avd_recurrent_deferral'
    archive,repo=avd_assets(a)
    base=a.recurrent_prepared
    if not base:
        base=out/'reference';base.mkdir()
        for study,location in recurrent(a,base).items():compare(study,location)
    data=base/'source/ActiveVisionDataset'
    checkpoint=next((base/'checkpoint').rglob('*.index')).parent
    if digest(next(checkpoint.glob('*.data-00000-of-00001')))!='2203bea96d0b74e31953dbfe70ba67c0310841ab5b44394b7c0e4835f7eeb3cd':
        raise ValueError('Incorrect original inference checkpoint')
    if a.prepared_gate_training:
        prepared=a.prepared_gate_training
        train=prepared/'data/ActiveVisionDataset'
        shutil.copyfile(prepared/'train_jobs.json',out/'train_jobs.json')
    else:
        annotations=a.avd_v11_source
        if not annotations:
            annotations=out/'annotations'
            restore(archive,annotations,lambda parts:len(parts)==3 and parts[-1]=='annotations_new.json')
            members=annotations/'source_members';members.mkdir()
            for path in (annotations/'ActiveVisionDataset').glob('*/annotations_new.json'):
                (members/(path.parent.name+'.json')).symlink_to(path)
        execute(sys.executable,sc/'prepare.py',annotations,repo,archive,out)
        train=out/'data/ActiveVisionDataset'
    arr=base/'main.npz';fit=out/'fit.json'
    execute(a.torch_python,sc/'rollout.py','train',train,repo,arr,out)
    execute(a.torch_python,sc/'evaluate.py','fit',train,out,fit)
    execute(a.torch_python,sc/'rollout.py','test',data,repo,arr,out,'--fit',fit)
    execute(a.torch_python,sc/'evaluate.py','test',data,out,out/'results.json','--fit',fit,'--original',base/'official_routes.json.gz')
    execute(sys.executable,sc/'verify.py',repo,data,out,fit,out/'results.json',out/'verification.json')
    execute(a.tf_python,sc/'native_gate.py',repo,data,checkpoint,out/'test_traces.json.gz',fit,out/'results.json',out/'native_verification.json')
    execute(a.torch_python,sc/'audit_starts.py',data,out/'test_traces.json.gz',out/'start_audit.json')
    cohort=a.transfer_prepared
    if not cohort:
        cohort=out/'transfer';cohort.mkdir()
        a.recurrent_prepared=base
        for study,location in transfer(a,cohort).items():compare(study,location)
    other=a.transfer_source or cohort/'native/ActiveVisionDataset'
    raw=out/'transfer_routes.json.gz';summ=out/'transfer_results.json'
    execute(a.torch_python,sc/'transfer_actor.py',repo,cohort/'actor',arr,fit,cohort/'traces',raw)
    execute(sys.executable,sc/'transfer_score.py',repo,other,raw,cohort/'jobs.json.gz',summ)
    execute(sys.executable,sc/'transfer_verify.py',repo,other,raw,summ,out/'transfer_verification.json')
    execute(a.tf_python,sc/'transfer_native.py',repo,other,checkpoint,raw,summ,out/'transfer_native_verification.json')
    execute(sys.executable,sc/'utility.py',out/'results.json',summ,out/'utility.json')
    for name,expected in read(sc/'FULL_OUTPUT_HASHES.json').items():
        if digest(out/name)!=expected:
            raise ValueError('Full locally generated deferral output differs: '+name)
    return {'avd_recurrent_deferral':out}


def vantage(a,out):
    sc=ST/'vantage_provenance'
    flags=[]
    if a.vantage_repo:flags+=['--repo',a.vantage_repo]
    if a.molmo_repo:flags+=['--molmo',a.molmo_repo]
    if a.vantage_assets:
        local=out/'inputs';shutil.copytree(a.vantage_assets,local);flags+=['--assets',local]
    execute(a.vantage_python,sc/'reproduce.py','--work',out,*flags)
    return {'vantage_provenance':out}


def goal_switch(a,out):
    sc=ST/'avd_goal_switch'
    _,repo=avd_assets(a)
    base=a.recurrent_prepared
    if not base:
        base=out/'reference';base.mkdir()
        for study,location in recurrent(a,base).items():compare(study,location)
    cohort=a.transfer_prepared
    if not cohort:
        cohort=out/'transfer';cohort.mkdir()
        a.recurrent_prepared=base
        for study,location in transfer(a,cohort).items():compare(study,location)
    familiar=base/'source/ActiveVisionDataset'
    truth=a.transfer_source or cohort/'native/ActiveVisionDataset'
    actor=out/'familiar-actor'
    execute(sys.executable,sc/'prepare.py',familiar,actor)
    ck=next((base/'checkpoint').rglob('*.index')).parent
    weights=base/'main.npz'
    configs=(('familiar',familiar,actor,base/'official_routes.json.gz'),
             ('unfamiliar',truth,cohort/'actor',cohort/'traces'))
    for name,data,masked,reference in configs:
        raw=out/(name+'.json.gz');res=out/(name+'_results.json');scope=out/(name+'_scope.json')
        execute(a.torch_python,sc/'actor.py',name,repo,masked,weights,reference,raw)
        execute(sys.executable,sc/'score_switch.py',data,raw,res)
        execute(sys.executable,sc/'verify.py',repo,data,raw,res,out/(name+'_verification.json'))
        execute(sys.executable,sc/'compare_goals.py',data,raw,scope)
        execute(sys.executable,sc/'command_control.py',data,raw,out/(name+'_commands.json'))
        execute(a.tf_python,sc/'native.py',repo,data,ck,raw,res,out/(name+'_native.json'))
        execute(a.tf_python,sc/'native.py',repo,data,ck,raw,res,out/(name+'_scope_native.json'),'--scope',scope)
    execute(sys.executable,sc/'witness.py',repo,truth,out/'unfamiliar.json.gz',out/'unfamiliar_scope.json',out/'witness.json')
    for name,expected in read(sc/'FULL_OUTPUT_HASHES.json').items():
        if digest(out/name)!=expected:raise ValueError('Full switched-goal output differs: '+name)
    return {'avd_goal_switch':out}


def compare(study,out):
    checks={}
    for name in SUMMARY_FILES[study]:
        observed=aggregate(study,name,read(out/name)); reference=read(ST/study/'expected'/name)
        if observed!=reference:raise ValueError('Aggregate differs: '+study+'/'+name)
        checks[name]='identical'
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('track',choices=('recurrent','hsr','house','transfer','deferral','goal-switch','vantage','all'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache/wsrlfu-retained')
    p.add_argument('--torch-python',type=Path,default=Path(sys.executable))
    p.add_argument('--tf-python',type=Path,default=Path(sys.executable))
    p.add_argument('--vantage-python',type=Path,default=Path(sys.executable))
    for option in ('avd-archive','weights-archive','schmid-repo','avd-v11-work','avd-v11-source','hsr-learned','hsr-closed','hsr-visual','obchange-zip','dino-weights','recurrent-prepared','transfer-source','transfer-prepared','prepared-gate-training','vantage-repo','molmo-repo','vantage-assets'):p.add_argument('--'+option,type=Path)
    a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,v.absolute())
    a.cache.mkdir(parents=True,exist_ok=True)
    a.work.mkdir(parents=True,exist_ok=True)
    if any(a.work.iterdir()):raise ValueError('Use an empty work directory; computed unredistributed sources are kept under it')
    tracks={'recurrent':recurrent,'hsr':hsr,'house':house,'transfer':transfer,'deferral':deferral,'goal-switch':goal_switch,'vantage':vantage};outcomes={}
    for name in tracks if a.track=='all' else [a.track]:
        if name in ('transfer','deferral','goal-switch') and a.track=='all' and not a.recurrent_prepared:a.recurrent_prepared=a.work/'recurrent'
        if name in ('deferral','goal-switch') and a.track=='all' and not a.transfer_prepared:a.transfer_prepared=a.work/'transfer'
        out=a.work/name;out.mkdir()
        for study,where in tracks[name](a,out).items():outcomes[study]=compare(study,where)
    save(a.work/'verification.json',outcomes)

if __name__=='__main__':main()
