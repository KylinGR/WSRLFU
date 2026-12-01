"""Independently execute native TensorFlow and original AVD sensing for transfer gain/loss stress cases."""
import argparse
from collections import Counter
from pathlib import Path
import json
import sys
from transfer_score import load, aliases, catalog

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"avd_recurrent_history"))
from graph_check import ACTIONS, author, digest, np, tf


def check(a):
    tf.compat.v1.disable_eager_execution()
    graph=tf.Graph();meta=next(a.checkpoint.glob("*.meta"))
    with graph.as_default(): saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    t=lambda n:graph.get_tensor_by_name(n+":0")
    q=t("add");inp=[t("Placeholder"+("_"+str(j) if j else "")) for j in range(10)]
    zeros=[t("main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState"+("_"+str(j) if j else "")+"/zeros"+("_1" if k else "")) for j in range(3) for k in range(2)]
    exits=[t("main/rnn_layers/main_rnn/while/Exit_"+str(j)) for j in range(2,8)]
    envclass,_,_=author(a.repo.resolve());_,conf=catalog(a.repo)
    raw=load(a.traces);stats=json.loads(a.results.read_bytes());sample=[]
    for mode in ("detector","once"):
        examples=stats["first_changed_cases"][mode]
        ids={}
        for name,ex in sorted(examples.items()):
            ids.setdefault((ex["suite"],ex["index"]),[]).append(name)
        for sj in sorted(ids):
            r=next(r for r in raw[mode] if tuple(r["ticket"][:2])==sj)
            sample.append((mode,r,ids[sj]))
    checks=Counter();details=[]
    cfg=tf.compat.v1.ConfigProto(device_count={"GPU":0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=1)
    with tf.compat.v1.Session(graph=graph,config=cfg) as sess:
        saver.restore(sess,str(meta)[:-5])
        for mode,record,reasons in sample:
            su,j,obj,fr,s=record["ticket"]
            env=envclass();env.data_path=str(a.data.resolve());env.scene_name=s
            env.set_object_detector("faster_rcnn");env.set_test_modus(True);env.set_use_bottlenecks(True)
            env.target_object_name=next(n for n,x in conf["instance_names"].items() if x==obj)
            env.target_object_id=obj;env.target_object_idx=obj-1;env.ids=list(aliases(conf,obj))
            env.annotations=json.loads((a.data/s/"annotations_new.json").read_bytes())
            env.cur_image_name=fr;env.nof_steps=0;env.done=False;env.info={"success":False,"total_reward":0}
            env.pred_boundary_box=None;env.set_of_visited_poses=set();env.write_out_statistics=lambda:None
            obs=env.create_observation();state=None;first=True
            events=[]
            for step in range(1,126):
                feed=dict(zip(inp,[1.,1.,0.,0.,1,1]+[np.asarray(o,dtype=np.float32)[None,...] for o in obs]))
                if state is not None:feed.update(zip(zeros,state))
                qq,*state=sess.run([q,*exits],feed);scores=qq[0]
                act=int(scores.argmax());take=act;fr=env.cur_image_name
                if act==0 and first:
                    first=False
                    confidence=float(obs[1][obj-1][4]);node=env.annotations[fr]
                    choices=[k for k in range(1,7) if node[ACTIONS[k]] and node[ACTIONS[k]]!=fr]
                    if choices and step<125 and (mode=="once" or confidence<.1):
                        take=max(choices,key=lambda k:(scores[k],-k))
                cmd=[take if 1<=take<=4 else 0,take-4 if take>=5 else 0,int(not take)]
                obs,_,ended,info=env.step(cmd)
                events.append([fr,act,take,env.cur_image_name if take else None])
                if ended or not take:break
            assert events==record["events"],(mode,su,j,reasons)
            source_correct=bool(info["success"])
            if take==0:
                proposal=env.get_object_candidates()
                env.define_target_boundary([proposal[k][obj-1] for k in range(4,8)],True);env.ids=[obj]
                exact=bool(env.pred_boundary_box is not None and env.check_proposal()[0])
            else:exact=False
            for reason in reasons:
                criterion,change=reason.split("/")
                after="correct" if (source_correct if criterion=="native" else exact) else ("wrong" if take==0 else "open")
                assert change.split("_to_")[1]==after
            checks["complete_policy_source_paths"]+=1;checks["source_policy_actions"]+=len(events)
            checks["native_deferrals"]+=sum(old!=take for fr,old,take,nxt in events)
            details.append(dict(mode=mode,suite=su,idx=j,room=s,target=obj,reasons=reasons,actions=len(events)))
    a.out.write_text(json.dumps(dict(checks=checks,stress_cases=details,trace_sha256=digest(a.traces),source_graph_sha256=digest(meta)),
                                sort_keys=True,indent=2)+"\n")
    print(checks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","checkpoint","traces","results","out"):
        p.add_argument(k,type=Path)
    check(p.parse_args())
