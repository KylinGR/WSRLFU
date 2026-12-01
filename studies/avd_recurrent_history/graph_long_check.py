"""Compare genuine self-driven native TF and camera trajectories with the independent checkpoint replay."""
import argparse
from collections import defaultdict,Counter
import gzip
import json
from pathlib import Path
from graph_check import tf,np,contexts,ACTIONS,digest

def compare(a):
    tf.compat.v1.disable_eager_execution()
    _,envs,_,_,_=contexts(a.repo.resolve(),a.data.resolve())
    detail=json.loads(gzip.decompress(a.job_results.read_bytes()))['published_driver']
    ref=json.loads(gzip.decompress(a.sealed.read_bytes()))
    ordered=sorted(detail,key=lambda r:(r['suite']!='exploration',r['idx']))
    grouped=defaultdict(list)
    for r in ordered:grouped[(r['scene'],r['target'])].append(r)
    selected=[]
    for k,rows in sorted(grouped.items()):
        for ix in ((len(rows)-1)//4,3*(len(rows)-1)//4):selected.append((rows[ix],'stratum_quartile'))
    for tag,sequence in [('long_success',[r for r in ordered if r['stop']=='success' and r['steps']>60]),
                         ('wrong_first_report',[r for r in ordered if r['stop']=='wrong_proposal']),
                         ('deadline',[r for r in ordered if r['stop']=='step_limit']),
                         ('latest_success',sorted([r for r in ordered if r['stop']=='success'],key=lambda r:-r['steps']))]:
        row=next((r for r in sequence if r not in [rr for rr,_ in selected]),None)
        if row:selected.append((row,tag))
    meta=next(a.checkpoint.glob('*.meta'));graph=tf.Graph()
    with graph.as_default():saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    t=lambda k:graph.get_tensor_by_name(k+':0')
    q=t('add');inp=[t('Placeholder'+('_'+str(k) if k else '')) for k in range(10)]
    zero=[t('main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState'+('_'+str(i) if i else '')+'/zeros'+('_1' if j else '')) for i in range(3) for j in range(2)]
    exits=[t('main/rnn_layers/main_rnn/while/Exit_'+str(k)) for k in range(2,8)]
    cfg=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=a.threads,inter_op_parallelism_threads=1)
    reports=[]
    with tf.compat.v1.Session(graph=graph,config=cfg) as sess:
        saver.restore(sess,str(meta)[:-5])
        for row,tag in selected:
            room,obj=row['scene'],row['target'];env=envs[room,obj];rr=ref[room+'/'+str(obj)]
            idx=next(frame for suite,i,frame in rr['official'] if i==row['idx'] and suite==row['suite'])
            names=rr['names'];ix={n:i for i,n in enumerate(names)}
            env.cur_image_name=names[idx];env.nof_steps=0;env.done=False;env.info={'success':False,'total_reward':0}
            env.pred_boundary_box=None;env.should_have_proposed=False;env.set_of_visited_poses=set()
            # Statistics output is observational. Suppress the author's external file write at episode end.
            env.write_out_statistics=lambda:None
            states=None;route=[];margin=[];obs=env.create_observation()
            for step in range(125):
                feed=dict(zip(inp,[1.,1.,0.,0.,1,1]+[np.asarray(x,dtype=np.float32)[None,...] for x in obs]))
                if states is not None:feed.update(zip(zero,states))
                values,*states=sess.run([q,*exits],feed);act=int(values[0].argmax())
                sorted_q=np.sort(values[0]);margin.append(float(sorted_q[-1]-sorted_q[-2]));before=ix[env.cur_image_name]
                move=[0,0,int(act==0)]
                if 1<=act<=4:move[0]=act
                elif act in (5,6):move[1]=act-4
                obs,_,done,info=env.step(move)
                route.append([before,act,-1 if act==0 else ix[env.cur_image_name]])
                if done or act==0:break
            outcome='success' if info['success'] else ('wrong_proposal' if act==0 else 'step_limit')
            other=rr['paths'][str(idx)][:row['steps']]
            diff=next((i for i,(n,m) in enumerate(zip(route,other)) if n!=m),None)
            if diff is None and len(route)!=len(other):diff=min(len(route),len(other))
            reports.append(dict(scene=room,target=obj,suite=row['suite'],catalog_index=row['idx'],selection=tag,start_frame=names[idx],native_steps=len(route),
                  other_steps=row['steps'],native_outcome=outcome,other_outcome=row['stop'],first_divergence=diff,minimum_native_q_margin=min(margin),
                  identical_source_action_successor_trace=route==other,greedy_native_route=route))
    stats=Counter();terms=Counter()
    for r in reports:
        stats['jobs']+=1;stats['exact_paths']+=r['identical_source_action_successor_trace'];stats['equal_outcomes']+=r['native_outcome']==r['other_outcome']
        stats['total_native_decisions']+=r['native_steps'];stats['jobs_over_60']+=r['native_steps']>60;terms[r['native_outcome']]+=1
    output=dict(checks=stats,native_terminal_counts=terms,torch_original_jobs_sha256=digest(a.job_results),
         torch_original_sealed_paths_sha256=digest(a.sealed),tf_version=tf.__version__,rows=reports)
    a.output.write_text(json.dumps(output,sort_keys=True,indent=2)+'\n');print(stats,terms,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('repo','data','checkpoint','sealed','job_results','output'):p.add_argument(n,type=Path)
    p.add_argument('--threads',type=int,default=4);a=p.parse_args();compare(a)
