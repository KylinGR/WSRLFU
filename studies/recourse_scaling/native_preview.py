"""Previously measured two-preview Go2 branches, checked using an independent planar cell overlay."""
from collections import defaultdict
from itertools import product
import hashlib,json,time
import numpy as np
from model import ROOT,Arc
from general import solve
from independent import affine_policies

def build(table):
    graph=[]
    def after(ids,checks):
        opts=[]
        for a in ('pass','wait','descend'):
            rows=[table[i]['_'.join((*checks,a))] for i in ids]; valid=np.asarray([v['source'] and v['ok'] for v in rows]);x=np.zeros(2);x[int(a=='wait')]=np.mean(valid);b=np.mean([v['time'] for v in rows])+90*(1-valid.mean());opts.append(Arc(a,b,tuple(x)))
        for look in ('side','probe'):
            if look in checks:continue
            groups=defaultdict(list)
            for i in ids:
                cue=table[i]['_'.join((*checks,look,'pass'))][look];assert cue is not None;groups[cue].append(i)
            kids=tuple((len(v)/len(ids),after(v,(*checks,look))) for s,v in sorted(groups.items()));opts.append(Arc(look,0.,(0.,0.),kids))
        graph.append(opts);return len(graph)-1
    front=defaultdict(list)
    for i,t in enumerate(table):front[t['pass']['front']].append(i)
    assert len(front)==1;after(next(iter(front.values())),());return graph

def clip(poly,f):
    if not len(poly):return []
    # Keep f[0]+f[1:]*x <= 0. Use a slack only to classify boundary roundoff.
    vals=[f[0]+f[1:]@p for p in poly];out=[]
    for j,a in enumerate(poly):
        k=(j+1)%len(poly);b=poly[k];u=vals[j];v=vals[k];ka=(u<=1.e-11);kb=(v<=1.e-11)
        if ka:out.append(a)
        if ka!=kb:
            t=float(np.clip(u/(u-v),0,1));out.append(a+t*(b-a))
    return out

def planes(a):
    seen={}
    for line in a: seen.setdefault(tuple(line),line)
    return list(seen.values())

def area(p):
    if len(p)<3:return 0.
    d=np.array(p);return .5*abs(np.dot(d[:,0],np.roll(d[:,1],1))-np.dot(d[:,1],np.roll(d[:,0],1)))

def cells(values,w):
    out=[];dom=np.array([[0,0],[w,0],[w,w],[0,w]],float)
    for p in values:
        reg=list(dom)
        for other in values:
            reg=clip(reg,p-other)
            if not reg: break
        if area(reg)>1.e-11:out.append((p,reg))
    assert abs(sum(area(poly) for _,poly in out)-w*w)<1.e-7*max(1,w*w)
    return out

def best_overlay(a,b,w):
    if not w:
        m=min(x[0] for x in a)-min(x[0] for x in b);return [m,-m],None
    one,two=map(planes,[a,b]);ca=cells(one,w);cb=cells(two,w);ex=[];ret=[]
    for p,r in ca:
        for q,_ in cb:
            ij=r
            for other in two:
                ij=clip(ij,q-other)
                if not ij:break
            for point in ij:ex.append(float((p-q)[0]+(p-q)[1:]@point))
    return [max(ex),-min(ex)],[len(ca),len(cb)]

def compressed_planes(g,w):
    # Discard a local plane only after its globally minimizing polygon has zero area.
    levels=[]; largest=0
    for j,actions in enumerate(g):
        by_action=[]
        for a in actions:
            children=[levels[k] for pr,k in a.after]
            cnt=int(np.prod([len(x) for x in children],dtype=object));assert cnt<=512
            src=np.array((a.fixed,*a.sources)); options=[]
            for branches in product(*children):
                v=src.copy()
                for (mass,k),vec in zip(a.after,branches):v+=mass*vec
                options.append(v)
            unique=planes(options);largest=max(largest,len(options));by_action.append(unique)
        if j+1==len(g):return by_action,largest
        total=planes([v for actions in by_action for v in actions]);levels.append([min(total,key=lambda v:v[0])]) if not w else levels.append([v for v,_ in cells(total,w)])

def run():
    f=ROOT.parent/'door_probe_patrol'/'fit_table.json';table=json.loads(f.read_bytes());assert len(table)==96 and all(len(t)==15 for t in table);g=build(table);n=[]
    for opts in g:
        n.append([int(np.prod([sum(n[j]) for _,j in a.after],dtype=object)) for a in opts])
    ids=[j for j,a in enumerate(g[-1]) if a.name in ('side','probe')]; count=[n[-1][i] for i in ids]; full_guard=bool(max(count)>512 or np.prod(count)>100000);out=[]
    for width in (90.,11.25,0.):
        start=time.perf_counter();normal,largest=compressed_planes(g,width);ref,regions=best_overlay(normal[ids[0]],normal[ids[1]],width);dt=time.perf_counter()-start;start=time.perf_counter();direct=[solve(g,a,b,[0,0],[width,width]) for a,b in [ids,ids[::-1]]]; assert all(x['status']==0 for x in direct);M=[x['gap'] for x in direct]; assert np.max(abs(np.array(M)-ref))<1.e-7
        out.append(dict(width=width,directed_max_side_minus_probe_and_reverse=M,cell_check=ref,region_counts=regions,max_materialized_local_combinations=largest,mip=direct,cell_seconds=dt,mip_seconds=time.perf_counter()-start));
    global_check=[]
    for width in (90.,11.25,0.):
        normal,_=compressed_planes(g,width);res=[]
        for a in range(len(g[-1])):
            gaps=[]
            for b in range(len(g[-1])):
                if a==b:continue
                bounds,_=best_overlay(normal[a],normal[b],width);ans=solve(g,a,b,[0,0],[width,width]);assert ans['status']==0 and abs(bounds[0]-ans['gap'])<1.e-7
                gaps.append(ans['gap'])
            res.append(dict(action=g[-1][a].name,maximum_pairwise_excess=max(gaps),certified=max(gaps)<=1.e-8))
        global_check.append(dict(width=width,actions=res))
    return dict(source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),fit_layouts=12,native_episodes=15*len(table),source_paths_per_world=15,worlds=len(table),nodes=len(g)-1,per_root_continuations=count,normal_form_size_guard=full_guard,order=['side-probe','probe-side'],bounds=out,post_primary_all_five_roots=global_check)
if __name__=='__main__':
    ans=run();(ROOT/'native_preview.json').write_text(json.dumps(ans,sort_keys=True,indent=2)+'\n');print([(x['width'],x['cell_check']) for x in ans['bounds']]);
