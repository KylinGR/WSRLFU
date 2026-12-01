"""Direct CPU replay of the authors' TF1 meta graph and original Python observation/step implementation."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
import numpy as np
import tensorflow as tf

ACTIONS=('propose','forward','backward','left','right','rotate_ccw','rotate_cw')
REV='86f684643cab23337d3aca5deb6e164fae52c63b'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def author(repo):
    assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==REV
    assert not subprocess.check_output(['git','-C',repo,'status','--porcelain','--','ActiveVisualObjectSearch.py','Brain.py','RL_agent.py','config.py','test_setups'])
    sys.path.insert(0,str(repo))
    from ActiveVisualObjectSearch import ActiveVisualObjectSearchEnv
    from config import instance_names,config
    return ActiveVisualObjectSearchEnv,instance_names,config
def contexts(repo,data):
    Env,names,conf=author(repo);pairs=set();cases=[];sources={};unavailable=[];inventory={}
    for split in ('exploration_familiar_objects_unfamiliar_scenes','approaching_familiar_objects_unfamiliar_scenes'):
        with (repo/'test_setups'/split).open() as f:
            pairs.update((s,n,names[n]) for s,n,frame in csv.reader(f))
    for scene,name,obj in sorted(pairs):
        env=Env();env.data_path=str(data);env.set_use_bottlenecks(True)
        env.set_object_detector('faster_rcnn');env.set_test_modus(True);env.scene_name=scene
        env.target_object_name=name;env.target_object_id=obj;env.target_object_idx=obj-1;env.ids=[obj]
        env.annotations=json.loads((data/scene/'annotations_new.json').read_bytes());sources[scene,obj]=env
        edges=sorted((fr,i,to) for fr,node in env.annotations.items() for i,a in enumerate(ACTIONS[1:],1)
                     if (to:=node[a]) and to in env.annotations)
        inventory[scene+'/'+str(obj)]=len(edges)
        for k in np.linspace(0,len(edges)-1,min(32,len(edges)),dtype=int):
            start,move,dest=edges[k];rows=[]
            try:
                for frame in (start,dest):
                    env.cur_image_name=frame
                    rows.append([np.asarray(x,dtype=np.float32) for x in env.create_observation()])
            except FileNotFoundError as exc:
                unavailable.append([scene,obj,start,move,dest,Path(exc.filename).name]);continue
            cases.append((dict(room=scene,target_id=obj,start=start,edge=ACTIONS[move],edge_index=move,destination=dest,
                start_mask=rows[0][2].astype(int).tolist(),destination_mask=rows[1][2].astype(int).tolist()),rows))
    return cases,sources,inventory,unavailable,conf
def inspect_illegal(sources,conf):
    tested=[]
    for (scene,obj),env in sorted(sources.items()):
        for ai,a in enumerate(ACTIONS[1:5],1):
            missing=next((frame for frame,node in sorted(env.annotations.items()) if node[a]==''),None)
            if missing is None:continue
            env.cur_image_name=missing;env.done=False;env.nof_steps=0;env.pred_boundary_box=None
            env.previous_certainty=0;env.previous_distance=0
            _,reward,done,_=env.step([ai,0,0])
            assert env.cur_image_name==missing and reward==conf['illegal_movement_punishment'] and not done
            tested.append(dict(room=scene,target_id=obj,frame=missing,edge=a,reward=reward))
    return tested
def compare_records(native,torch_rows):
    rows=json.loads(torch_rows.read_bytes())
    indexed={k:{(fr,to):(q1,q2) for fr,to,q1,q2 in vals} for k,vals in rows.items()}
    steps=[[],[]];same=[0,0];matched=set()
    for rec in native['records']:
        key=rec['room']+'/'+str(rec['target_id']);pair=(rec['start'],rec['destination'])
        assert pair in indexed[key]
        target=indexed[key][pair];matched.add((key,*pair))
        for i,base in enumerate((rec['q_start'],rec['q_after'])):
            value=np.asarray(target[i]);assert value.shape==(7,)
            steps[i].append(float(np.abs(np.asarray(base)-value).max()))
            same[i]+=int(np.argmax(base)==value.argmax())
    return dict(native_paths=len(native['records']),matched_unique_directed_source_target_pairs=len(matched),
                argmax_agreement_by_step=same,max_abs_q_error_by_step=[max(x) for x in steps],
                mean_pathwise_max_abs_q_error_by_step=[float(np.mean(x)) for x in steps],
                other_rows_sha256=digest(torch_rows))

def run(a):
    tf.compat.v1.disable_eager_execution()
    paths,sources,counts,skipped,config=contexts(a.repo.resolve(),a.data.resolve())
    invalid=inspect_illegal(sources,config)
    meta=next(a.checkpoint.glob('*.meta'));prefix=str(meta)[:-5]
    graph=tf.Graph()
    with graph.as_default():
        saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    T=lambda n:graph.get_tensor_by_name(n+':0')
    q=T('add')
    assert q.op.inputs[0].op.name=='main/rl_layer_advantage_1/add' and q.op.inputs[1].op.name=='Sub'
    inputs=[T('Placeholder'+('_'+str(k) if k else '')) for k in range(10)]
    zero=[T('main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState'+('_'+str(i) if i else '')+'/zeros'+('_1' if j else ''))
          for i in range(3) for j in range(2)]
    exits=[T('main/rnn_layers/main_rnn/while/Exit_'+str(k)) for k in range(2,8)]
    def feed(seq,n,length):
        # The first six placeholders follow the order in Brain.createNetwork. Four observations follow.
        return dict(zip(inputs,[1.,1.,0.,0.,length,n]+[np.stack([obs[j] for obs in seq]) for j in range(4)]))
    config_tf=tf.compat.v1.ConfigProto(device_count={'GPU':0},allow_soft_placement=False,
         intra_op_parallelism_threads=a.threads,inter_op_parallelism_threads=1)
    records=[];maxerr=0.;first_error=0.;action_agreements=0
    with tf.compat.v1.Session(graph=graph,config=config_tf) as session:
        saver.restore(session,prefix)
        for start in range(0,len(paths),a.batch_size):
            block=paths[start:start+a.batch_size];n=len(block)
            first=feed([p[0] for _,p in block],n,1)
            q1,*states=session.run([q,*exits],first)
            second=feed([p[1] for _,p in block],n,1);second.update(zip(zero,states))
            q2=session.run(q,second)
            both=session.run(q,feed([obs for _,pair in block for obs in pair],n,2)).reshape(n,2,7)
            first_error=max(first_error,float(np.max(np.abs(both[:,0]-q1))))
            maxerr=max(maxerr,float(np.max(np.abs(both[:,1]-q2))))
            assert np.allclose(both[:,0],q1,rtol=5e-5,atol=2e-4)
            assert np.allclose(both[:,1],q2,rtol=5e-5,atol=2e-4),(maxerr,first_error)
            for i,(desc,_) in enumerate(block):
                i1=int(q1[i].argmax());i2=int(q2[i].argmax())
                assert int(both[i,0].argmax())==i1 and int(both[i,1].argmax())==i2
                action_agreements+=2
                desc.update(q_start=q1[i].tolist(),q_after=q2[i].tolist(),argmax_start=i1,argmax_after=i2,
                    start_argmax_masked_out=not bool(desc['start_mask'][i1]),
                    after_argmax_masked_out=not bool(desc['destination_mask'][i2]))
                records.append(desc)
    data=dict(tensorflow=tf.__version__,batch_size=a.batch_size,cpu_threads=a.threads,checkpoint_sha256={p.name:digest(p) for p in sorted(a.checkpoint.glob('network-dqn-315000.*'))},
        original_repository_commit=REV,scheduled_legal_edge_counts=counts,selected_records=len(records),skipped_paths=skipped,
        native_action_order=ACTIONS,stepwise_vs_sequence_max_abs_q_start=first_error,stepwise_vs_sequence_max_abs_q_after=maxerr,
        stepwise_vs_sequence_argmax_agreements=action_agreements,
        invalid_argmax_in_sample=sum(r[k] for r in records for k in ('start_argmax_masked_out','after_argmax_masked_out')),
        upstream_environment_illegal_translation_probes=invalid,
        inference=dict(keep_prob=1.,keep_prob_per_input=1.,image_noise=0.,detector_noise=0.,epsilon=0.,test_mode=True,
                       checkpoint_q_tensor=q.name,action_selection='unmasked argmax, allowed actions enter the network',rnn_zero_on_start=True),
        records=records)
    if a.torch_rows:data['cross_framework']=compare_records(data,a.torch_rows)
    a.output.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print({k:v for k,v in data.items() if k in ('selected_records','skipped_paths','stepwise_vs_sequence_max_abs_q_start','stepwise_vs_sequence_max_abs_q_after','invalid_argmax_in_sample','stepwise_vs_sequence_argmax_agreements')})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','data','checkpoint','output'):p.add_argument(n,type=Path)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--torch-rows',type=Path,help='Compare optional [start,destination,q_start,q_after] PyTorch lists, grouped by room/target_id.')
    a=p.parse_args();run(a)
