"""Verify complete sealed command sequences and exact boxes for all six distinct old views using original TensorFlow."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from collect import catalog,ROOT
sys.path.insert(0,str(ROOT/"avd_recurrent_history"))
from graph_check import ACTIONS,author,tf,np


def check(a):
    data=json.loads(a.cases.read_bytes())
    groups,conf=catalog(a.repo);cls,_,_=author(a.repo.resolve())
    verified={};counts=Counter()
    meta=next(a.checkpoint.glob("*.meta"));graph=tf.Graph()
    tf.compat.v1.disable_eager_execution()
    with graph.as_default():saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    t=lambda n:graph.get_tensor_by_name(n+":0")
    inputs=[t("Placeholder"+("_"+str(k) if k else "")) for k in range(10)]
    zeros=[t("main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState"+("_"+str(j) if j else "")+"/zeros"+("_1" if k else "")) for j in range(3) for k in range(2)]
    ends=[t("main/rnn_layers/main_rnn/while/Exit_"+str(k)) for k in range(2,8)]
    cfg=tf.compat.v1.ConfigProto(device_count={"GPU":0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=1)
    with tf.compat.v1.Session(graph=graph,config=cfg) as sess:
        saver.restore(sess,str(meta)[:-5])
        for r in data["rows"]:
            room,obj=r["room"],r["requested_id"];assert (room,obj) in groups
            arr=np.load(a.traces/(room+"-"+str(obj)+".npy"),allow_pickle=False)
            for old in r["old_views"]:
                key=(room,obj,old["frame"])
                if key in verified:
                    assert verified[key]==(r["common_physical_suffix_sha256"],r["terminal_exact_IoU"])
                    continue
                env=cls();env.data_path=str(a.data.resolve());env.scene_name=room;env.set_test_modus(True)
                env.set_use_bottlenecks(True);env.set_object_detector("faster_rcnn")
                env.target_object_name=r["requested_name"];env.target_object_id=obj;env.target_object_idx=obj-1;env.ids=[obj]
                env.annotations=json.loads((a.data/room/"annotations_new.json").read_bytes())
                env.cur_image_name=old["frame"];env.nof_steps=0;env.done=False;env.pred_boundary_box=None;env.set_of_visited_poses=set()
                env.write_out_statistics=lambda:None;state=None;obs=env.create_observation();path=[]
                for n in range(125):
                    feed=dict(zip(inputs,[1.,1.,0.,0.,1,1]+[np.asarray(v,dtype=np.float32)[None,...] for v in obs]))
                    if state is not None:feed.update(zip(zeros,state))
                    q,*state=sess.run([t("add"),*ends],feed)
                    ac=int(q[0].argmax());assert ac==int(arr[old["index"],n])
                    cmd=[ac if 1<=ac<=4 else 0,ac-4 if ac>=5 else 0,int(ac==0)]
                    if n==0:assert ACTIONS[ac]==old["original_incoming_command"]
                    obs,_,done,info=env.step(cmd);path.append(env.cur_image_name if ac else None)
                    if ac==0 or done:break
                assert info["success"] and path[0]==r["common_arrival"] and path[-1] is None
                assert len(path)==r["entire_job_actions"] and env.cur_image_name==r["terminal_frame"]
                new=hashlib.sha256(json.dumps(path[1:],separators=(",",":")).encode()).hexdigest()
                boxes=env.get_object_candidates();env.define_target_boundary([boxes[k][obj-1] for k in range(4,8)],True)
                ok,iou,_=env.check_proposal();assert ok and iou==r["terminal_exact_IoU"] and new==r["common_physical_suffix_sha256"]
                verified[key]=(new,iou);counts["distinct_old_views_complete_trajectories"]+=1;counts["complete_policy_steps"]+=len(path)
            counts["official_witnesses"]+=1
    a.out.write_text(json.dumps(dict(checks=counts,original_checkpoint_graph_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),
                                    witness_file_sha256=hashlib.sha256(a.cases.read_bytes()).hexdigest()),sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","checkpoint","traces","cases","out"):p.add_argument(k,type=Path)
    check(p.parse_args())
