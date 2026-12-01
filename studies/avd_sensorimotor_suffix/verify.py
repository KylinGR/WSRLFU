"""Rebuild anonymous predecessor classes; check all selected long-horizon semantic contrasts in the native TF graph."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'avd_recurrent_history'))
from graph_check import contexts,tf,np


def choose(data,tables,reference):
    requested=defaultdict(dict);counts={}
    for condition,table in tables.items():
        room,target=condition.split('/');target=int(target)
        names=table['names'];source=json.loads((data/room/'annotations_new.json').read_bytes())
        for depth in (1,2,4,8,16):
            same=defaultdict(list);odom=defaultdict(list)
            for ix,tape in enumerate(table['routes']):
                if len(tape)<=depth or tape[0][2]==ix:continue
                prefix=tape[1:depth+1]
                key=tuple(tuple(r[:2]) for r in prefix[:-1]) + ((prefix[-1][0],),)
                record=source[names[ix]].get('faster_rcnn_proposals');bit=record is not None and record[2][target-1]>0
                same[bit,key].append(ix);odom[bit,key,tape[0][1]].append(ix)
            for setting,classes in [('window',same),('all_commands',odom)]:
                c=Counter()
                for origins in classes.values():
                    if len(origins)<2:continue
                    class_={any(b[4]==target for b in source[names[x]]['bounding_boxes']) for x in origins}
                    if len(class_)==1:continue
                    c['opposite_visibility']+=1
                    tapes=[table['routes'][x][:depth+1] for x in origins]
                    nexts={t[-1][2] for t in tapes};cur=tapes[0][-1][0]
                    if len(nexts)>1:
                        c['opposite_divergent']+=1
                    elif min(nexts)>=0 and min(nexts)!=cur:
                        c['opposite_common_move']+=1
                    simple=all(len({r[0] for r in t})==len(t) and t[-1][2] not in {r[0] for r in t} for t in tapes)
                    if setting=='window' and (depth>=8 or (depth in (2,4) and simple)):
                        for x in origins:
                            requested[condition][x]=max(requested[condition].get(x,0),depth)
                original=reference['stratified'][condition+f'/{depth}/{setting}']
                for n in ('opposite_visibility','opposite_common_move','opposite_divergent'):
                    assert c[n]==original.get('groups/'+n,0)
                counts[condition+f'/{depth}/{setting}']=c
    return requested,counts


def run(a):
    tf.compat.v1.disable_eager_execution()
    raw=a.routes.read_bytes();tables=json.loads(gzip.decompress(raw))
    reference=json.loads(a.results.read_bytes())
    assert sha256(raw).hexdigest()==reference['sealed_routes_sha256']
    requests,checks=choose(a.data,tables,reference)
    _,envs,_,_,_=contexts(a.repo.resolve(),a.data.resolve())
    meta=next(a.checkpoint.glob('*.meta'));graph=tf.Graph()
    with graph.as_default():saver=tf.compat.v1.train.import_meta_graph(str(meta),clear_devices=True)
    tensor=lambda k:graph.get_tensor_by_name(k+':0')
    q=tensor('add');inp=[tensor('Placeholder'+('_'+str(k) if k else '')) for k in range(10)]
    zero=[tensor('main/rnn_layers/MultiRNNCellZeroState/LSTMCellZeroState'+('_'+str(i) if i else '')+'/zeros'+('_1' if j else '')) for i in range(3) for j in range(2)]
    exits=[tensor('main/rnn_layers/main_rnn/while/Exit_'+str(j)) for j in range(2,8)]
    cfg=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=a.threads,inter_op_parallelism_threads=1)
    checked=Counter();min_margin=None
    with tf.compat.v1.Session(graph=graph,config=cfg) as sess:
        saver.restore(sess,str(meta)[:-5])
        for condition,starts in requests.items():
            room,name=condition.split('/');env=envs[room,int(name)]
            tab=tables[condition];frames=tab['names'];indices={n:i for i,n in enumerate(frames)}
            for x,depth in sorted(starts.items()):
                env.cur_image_name=frames[x];env.nof_steps=0;env.done=False;env.info={'success':False,'total_reward':0}
                env.pred_boundary_box=None;env.should_have_proposed=False;env.set_of_visited_poses=set()
                env.write_out_statistics=lambda:None
                st=None;ob=env.create_observation()
                for i in range(depth+1):
                    po=indices[env.cur_image_name];obs=[np.asarray(o,dtype=np.float32) for o in ob]
                    native_hash=sha256(b''.join(obs[j].ravel().tobytes() for j in [0,1,3,2])).hexdigest()
                    assert native_hash==tab['observation_tensor_sha256'][po]
                    feed=dict(zip(inp,[1.,1.,0.,0.,1,1]+[o[None,...] for o in obs]))
                    if st is not None:feed.update(zip(zero,st))
                    y,*st=sess.run([q,*exits],feed);act=int(y[0].argmax())
                    vals=np.sort(y[0]);margin=float(vals[-1]-vals[-2]);min_margin=margin if min_margin is None else min(min_margin,margin)
                    command=[act if 1<=act<=4 else 0,act-4 if act>=5 else 0,int(act==0)]
                    ob,_,done,info=env.step(command)
                    nxt=-1 if act==0 else indices[env.cur_image_name]
                    assert [po,act,nxt]==tab['routes'][x][i],(condition,x,i)
                    checked['native_decisions']+=1;checked['complete_sensor_observations_byte_equal']+=1
                    if i<depth:assert act!=0 and not done
                checked['distinct_native_controller_starts']+=1
            print(condition,len(starts),flush=True)
    result=dict(checked=checked,independently_rebuilt_cells=len(checks),minimum_tested_q_margin=min_margin,
                checkpoint_graph_version=tf.__version__,sealed_routes_sha256=reference['sealed_routes_sha256'])
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','repo','checkpoint','routes','results','out'):p.add_argument(n,type=Path)
    p.add_argument('--threads',type=int,default=4)
    run(p.parse_args())
