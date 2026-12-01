"""Drive the publisher's TensorFlow graph and environment under all five command-preserving semantic witnesses."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from collect import catalog,ROOT
sys.path.insert(0,str(ROOT/'avd_recurrent_history'))
from graph_check import author,tf


def compare(a):
    tf.compat.v1.disable_eager_execution()
    graph=tf.Graph();meta=next(a.checkpoint.glob('*.meta'))
    with graph.as_default():saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    tensor=lambda n:graph.get_tensor_by_name(n+':0')
    q=tensor('add');inputs=[tensor('Placeholder'+('_'+str(k) if k else '')) for k in range(10)]
    zero=[tensor('main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState'+('_'+str(i) if i else '')+'/zeros'+('_1' if j else '')) for i in range(3) for j in range(2)]
    exits=[tensor('main/rnn_layers/main_rnn/while/Exit_'+str(k)) for k in range(2,8)]
    envclass,_,_=author(a.repo.resolve())
    registry,conf=catalog(a.repo);index=json.loads((a.traces/'index.json').read_bytes())
    geometry=json.loads(a.geometry.read_bytes());jobs=json.loads(gzip.decompress(a.details.read_bytes()))
    envs={};tables={};indices={};summaries=[]
    for (room,obj),rows in registry.items():
        k=f'{room}-{obj}';env=envclass();env.data_path=str(a.data.resolve());env.scene_name=room
        env.set_object_detector('faster_rcnn');env.set_test_modus(True);env.set_use_bottlenecks(True)
        env.target_object_name=next(n for n,v in conf['instance_names'].items() if v==obj)
        env.target_object_id=obj;env.target_object_idx=obj-1
        env.ids=next((conf[group] for group in ('nature_valley','soap','honey_bunches') if obj in conf[group]),[obj])
        env.annotations=json.loads((a.data/room/'annotations_new.json').read_bytes());env.write_out_statistics=lambda:None
        envs[k]=env;tables[k]=np.load(a.traces/(k+'.npy'));indices[k]={n:i for i,n in enumerate(index[k]['names'])}
    cfg=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=1)
    with tf.compat.v1.Session(graph=graph,config=cfg) as sess:
        saver.restore(sess,str(meta)[:-5])
        def replay(key,origin,steps):
            env=envs[key];row=index[key];ix=indices[key]
            env.cur_image_name=row['names'][origin];env.nof_steps=0;env.done=False;env.info={'success':False,'total_reward':0}
            env.pred_boundary_box=None;env.should_have_proposed=False;env.set_of_visited_poses=set()
            st=None;history=[];initial_state=None;obs=env.create_observation()
            for t in range(steps):
                o=[np.asarray(v,dtype=np.float32) for v in obs];cur=env.cur_image_name
                assert hashlib.sha256(b''.join(o[j].ravel().tobytes() for j in (0,1,3,2))).hexdigest()==row['observation_sha256'][ix[cur]]
                feed=dict(zip(inputs,[1.,1.,0.,0.,1,1]+[v[None,...] for v in o]))
                if st is not None:feed.update(zip(zero,st))
                scores,*st=sess.run([q,*exits],feed);ac=int(scores[0].argmax())
                if t==0:initial_state=np.concatenate([v.ravel() for v in st])
                assert ac==tables[key][origin,t]
                command=[ac if 1<=ac<=4 else 0,ac-4 if ac>=5 else 0,int(ac==0)]
                next_expected=cur
                if ac:
                    action_name=('propose','forward','backward','left','right','rotate_ccw','rotate_cw')[ac]
                    next_expected=env.annotations[cur][action_name] or cur
                obs,_,ended,info=env.step(command)
                assert env.cur_image_name==next_expected
                history.append(dict(frame=cur,command=ac,physical_next=env.cur_image_name,success=bool(info['success']),q_values=scores[0].tolist()))
                if ended or ac==0:break
            return history,initial_state
        for witness in geometry['groups']:
            k=f"{witness['room']}-{witness['target']}";own=[];states=[]
            for v in witness['old_views']:
                h,s=replay(k,indices[k][v['frame']],2)
                assert len(h)==2 and h[0]['command']==3 and h[0]['physical_next']==witness['present_view']['frame']
                assert h[1]['physical_next']==witness['next_view']['frame']
                own.append(h);states.append(s)
            assert [r['command'] for r in own[0]]==[r['command'] for r in own[1]]
            c0,c1=[np.asarray(rr[1]['q_values']) for rr in own]
            summaries.append(dict(scene=witness['room'],target=witness['target'],arrival=witness['present_view']['frame'],native_pair_steps=own,
                post_origin_hidden_state_l2=float(np.linalg.norm(states[0]-states[1])),same_view_q_l2=float(np.linalg.norm(c0-c1)),
                recovered_exact_visibility=[bool(v['named_boxes']) for v in witness['old_views']]))
        a.witness_check.write_text(json.dumps(dict(checked_pairs=len(summaries),native_decisions=4*len(summaries),by_pair=summaries),sort_keys=True,indent=2)+'\n')
        counts=Counter();sample=[]
        for (room,target),lst in sorted(registry.items()):
            key=f'{room}-{target}'
            for suite in ('exploration','approaching'):
                pool=[r for r in jobs if r['room']==room and r['target']==target and r['suite']==suite]
                rec=pool[(len(pool)-1)//2]   # fixed middle native catalog index, independent of endpoint
                r,_=replay(key,rec['old'],125)
                assert len(r)==rec['n'] and r[-1]['success']==rec['native']
                counts['verified_jobs']+=1;counts['verified_actions']+=len(r);counts['native_successes']+=rec['native']
                sample.append(dict(room=room,target=target,suite=suite,catalog_index=rec['idx'],length=len(r),success=rec['native']))
        a.out.write_text(json.dumps(dict(tensorflow_version=tf.__version__,checks=counts,selection='fixed median source order within each suite, room and target',sample=sample,
                                       command_witness_pairs=len(summaries)),sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','data','checkpoint','traces','details','geometry','witness_check','out'):p.add_argument(n,type=Path)
    compare(p.parse_args())
