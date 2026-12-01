"""Restore the unaltered TF1 source and independently execute contrasting post-switch histories."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from score_switch import load, correct

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"avd_recurrent_history"))
sys.path.insert(0,str(ROOT/"avd_recurrent_transfer"))
from collect import catalog
from graph_check import tf,np,author

def run(a):
    source=load(a.seal);report=json.loads(a.scores.read_bytes());_,conf=catalog(a.repo);Env,_,_=author(a.repo.resolve())
    meta=next(a.checkpoint.glob("*.meta"));tf.compat.v1.disable_eager_execution();graph=tf.Graph()
    with graph.as_default():saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    t=lambda n:graph.get_tensor_by_name(n+":0")
    q=t("add");ph=[t("Placeholder"+("_"+str(j) if j else "")) for j in range(10)]
    zeros=[t("main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState"+("_"+str(j) if j else "")+"/zeros"+("_1" if k else "")) for j in range(3) for k in range(2)]
    end=[t("main/rnn_layers/main_rnn/while/Exit_"+str(j)) for j in range(2,8)]
    cfg=tf.compat.v1.ConfigProto(device_count={"GPU":0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=1)
    cases={};done=set();counter=Counter()
    for typ in ("actual_success_with_immediate_divergence","opposite_with_common_new_correct_suffix","new_whole_common_correct","new_whole_common_wrong",
                "new_whole_common_open","opposite_with_mixed_strict_success","reset_repairs","reset_loses"):
        r=report["examples"].get(typ)
        if r:
            cases[typ]=r
    if a.scope:
        scopes=json.loads(a.scope.read_bytes())
        cases={}
        matched=scopes["scope_comparison"]
        items={} if matched is None else {"matched_goal_a":matched["a"],"matched_goal_b":matched["b"]}
        if scopes["previous_whole_agreement_counterexample"]:
            items["previous_whole_agreement_counterexample"]=scopes["previous_whole_agreement_counterexample"]
        for tag,v in items.items():
            s,old,new=v["room"],v["old_target"],v["new_target"];origins=v["origins"];arr=v["common_arrival"]
            c=source["cells"][f"{s}/{old}/{new}"];path=c["reset"][str(arr)]
            names=source["original"][f"{s}/{old}"]["names"]
            labels=json.loads((a.data/s/"annotations_new.json").read_bytes())
            ro="open" if path[-1][1] else ("correct" if correct(labels[names[path[-1][0]]],new,{new}) else "wrong")
            cases[tag]=dict(room=s,old_target=old,new_target=new,origins=origins,arrival=arr,
                            outcomes=dict(zip(map(str,origins),v["outcomes"])),reset_outcome=ro)
    with tf.compat.v1.Session(graph=graph,config=cfg) as sess:
        saver.restore(sess,str(meta)[:-5]);annotations={}
        def step(obs,state):
            feed=dict(zip(ph,[1.,1.,0.,0.,1,1]+[np.asarray(v,dtype=np.float32)[None,...] for v in obs]))
            if state is not None:feed.update(zip(zeros,state))
            score,*state=sess.run([q,*end],feed);return int(np.argmax(score[0])),state
        def cmd(ac):return [ac if 1<=ac<=4 else 0,ac-4 if ac>=5 else 0,int(ac==0)]
        for case,r in cases.items():
            s,old,new=r["room"],r["old_target"],r["new_target"];k=f"{s}/{old}/{new}"
            cell=source["cells"][k];baseline=source["original"][f"{s}/{old}"];names=baseline["names"]
            if s not in annotations:annotations[s]=json.loads((a.data/s/"annotations_new.json").read_bytes())
            for o in r["origins"]:
                for mode in ("carry","reset"):
                    uniq=(s,old,new,o,mode)
                    if uniq in done:continue
                    done.add(uniq);env=Env()
                    env.data_path=str(a.data.resolve());env.scene_name=s;env.set_use_bottlenecks(True);env.set_test_modus(True);env.set_object_detector("faster_rcnn")
                    env.annotations=annotations[s];env.cur_image_name=names[o];env.nof_steps=0;env.done=False;env.pred_boundary_box=None
                    env.info={"success":False,"total_reward":0};env.set_of_visited_poses=set();env.write_out_statistics=lambda:None
                    def set_goal(obj):
                        env.ids=[obj];env.target_object_id=obj;env.target_object_idx=obj-1
                        env.target_object_name=next(n for n,v in conf["instance_names"].items() if v==obj)
                    set_goal(old)
                    ac,state=step(env.create_observation(),None);fr,act,dst=baseline["paths"][str(o)][0]
                    assert ac==act and dst==r["arrival"] and ac>0
                    env.step(cmd(ac))
                    assert env.cur_image_name==names[dst]
                    set_goal(new);obs=env.create_observation()
                    if mode=="reset":state=None
                    expected=cell[mode][str(o if mode=="carry" else dst)]
                    counter["old_target_first_actions"]+=1
                    for j,(fr,gt,d) in enumerate(expected):
                        assert env.cur_image_name==names[fr]
                        ac,state=step(obs,state)
                        assert ac==gt,(case,k,o,mode,j,gt,ac)
                        obs,_,endok,info=env.step(cmd(ac));counter["new_target_actions"]+=1
                        if d>=0:assert env.cur_image_name==names[d]
                        if endok or ac==0:assert j+1==len(expected);break
                    outcome="correct" if info["success"] else ("open" if ac else "wrong")
                    target=r["outcomes"][str(o)] if mode=="carry" else r["reset_outcome"]
                    assert outcome==target
                    counter["complete_old_new_interface_paths"]+=1
    a.out.write_text(json.dumps(dict(cohort=source["cohort"],native_checks=counter,
                         sample=sorted(cases),original_graph_sha256=sha256(meta.read_bytes()).hexdigest(),
                         sealed_paths_sha256=sha256(a.seal.read_bytes()).hexdigest()),sort_keys=True,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","checkpoint","seal","scores","out"):p.add_argument(k,type=Path)
    p.add_argument("--scope",type=Path);run(p.parse_args())
