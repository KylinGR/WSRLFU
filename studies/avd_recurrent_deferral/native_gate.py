"""Check disclosed signature interventions against independently restored native TF1 weights and live author dynamics."""
import argparse
from collections import Counter
import gzip,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'avd_recurrent_history'))
from graph_check import tf,np,contexts,ACTIONS,digest

def decision(mode,fit,x,conf):
    if mode=='once':return True
    if mode=='never':return False
    if mode=='detector':return conf<fit['detector_cutoff']
    def prediction(m):return float(1/(1+np.exp(-np.clip(((np.asarray(x)-m['mean'])/m['scale'])@m['coefficients']+m['intercept'],-700,700))))
    p=prediction(fit['logistic'])
    if mode=='value':return prediction(fit['value_model'])-p>fit['value_cutoff']
    return p<(fit['primary_cutoff'] if mode=='learned' else float(mode.split('_')[1]))

def run(a):
    tf.compat.v1.disable_eager_execution();raw=json.loads(gzip.decompress(a.traces.read_bytes()));fit=json.loads(a.fit.read_bytes());res=json.loads(a.results.read_bytes())
    _,envs,_,_,_=contexts(a.repo.resolve(),a.data.resolve())
    selected=[]
    for mode in ('once','detector','learned','value','fixed_0.80'):
        roster=raw[mode]
        def mark(r,label):
            if all((m,c['ticket'])!=(mode,r['ticket']) for m,c,t in selected):selected.append((mode,r,label))
        changed=res['first_changed_cases'][mode]
        for tag in ('wrong_to_correct','correct_to_wrong','correct_to_open','wrong_to_open'):
            if tag not in changed:continue
            info=changed[tag];r=next(r for r in roster if r['ticket'][0]==info['suite'] and r['ticket'][1]==info['index'])
            mark(r,tag)
        first=next((r for r in sorted(roster,key=lambda r:(r['ticket'][0]!='exploration',r['ticket'][1])) if r['first'] and r['first']['chosen_deferral']),None)
        mark(first or roster[len(roster)//2],'first_defer_or_fixed_midpoint')
    meta=next(a.checkpoint.glob('*.meta'));graph=tf.Graph()
    with graph.as_default():saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    t=lambda k:graph.get_tensor_by_name(k+':0')
    q=t('add');inp=[t('Placeholder'+('_'+str(k) if k else '')) for k in range(10)]
    zero=[t('main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState'+('_'+str(i) if i else '')+'/zeros'+('_1' if j else '')) for i in range(3) for j in range(2)]
    exits=[t('main/rnn_layers/main_rnn/while/Exit_'+str(k)) for k in range(2,8)]
    cfg=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=1)
    reports=[];count=Counter()
    with tf.compat.v1.Session(graph=graph,config=cfg) as sess:
        saver.restore(sess,str(meta)[:-5])
        for mode,record,reason in selected:
            suite,j,obj,fr,s=record['ticket'];env=envs[s,obj];env.cur_image_name=fr;env.nof_steps=0;env.done=False
            env.pred_boundary_box=None;env.should_have_proposed=False;env.set_of_visited_poses=set();env.info={'success':False,'total_reward':0}
            env.write_out_statistics=lambda:None;obs=env.create_observation();state=None;first=None;history=[];route=[]
            for step in range(1,126):
                feed=dict(zip(inp,[1.,1.,0.,0.,1,1]+[np.asarray(o,dtype=np.float32)[None,...] for o in obs]))
                if state is not None:feed.update(zip(zero,state))
                values,*state=sess.run([q,*exits],feed);scores=values[0];act=int(scores.argmax());take=act;cur=env.cur_image_name
                detector=float(obs[1][obj-1][4]);node=env.annotations[cur]
                if act==0 and first is None:
                    legal=[k for k,edge in enumerate(ACTIONS) if k>0 and node[edge] and node[edge]!=cur]
                    prior=[v for old,v in history if old!=cur][:2];best=max(legal,key=lambda k:(scores[k],-k)) if legal else None
                    def logit(p):p=float(np.clip(p,.001,.999));return np.log(p/(1.-p))
                    x=[logit(detector),float(scores[0]-scores[best]) if legal else 0.,logit(max(prior,default=0.))]
                    change=bool(legal and step<125 and decision(mode,fit,x,detector))
                    if change:take=best
                    first=(cur,step,change)
                history=[(cur,detector)]+[(old,v) for old,v in history if old!=cur][:2]
                mv=[0,0,int(take==0)]
                if 1<=take<=4:mv[0]=take
                if take>4:mv[1]=take-4
                obs,_,done,info=env.step(mv);route.append([cur,act,take,None if take==0 else env.cur_image_name])
                if done or take==0:break
            expect=record['first'];assert first is None if expect is None else first==(expect['frame'],expect['step'],expect['chosen_deferral'])
            assert route==record['events'],(suite,j,mode)
            outcome='correct' if info['success'] else ('wrong' if take==0 else 'open')
            count['identical_full_native_trajectories']+=1;count['identical_native_steps']+=len(route);count['independently_reproduced_deferrals']+=bool(first and first[2])
            reports.append(dict(mode=mode,selection=reason,suite=suite,idx=j,room=s,obj=obj,native_outcome=outcome,native_actions=len(route)))
    a.out.write_text(json.dumps(dict(checks=count,stress_cases=reports,frozen_fit_sha256=digest(a.fit),test_trace_sha256=digest(a.traces)),indent=2,sort_keys=True)+'\n');print(count,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('repo','data','checkpoint','traces','fit','results','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
