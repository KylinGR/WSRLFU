"""Independent round replay, original PCD index scoring and source-access audit.

The reference actor receives a freshly granted support's anonymous geometry
and a dated index of its old support centers. Evaluation reads the original
_GT.anno only after checking the sealed actor output.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
VISUAL = HERE.parent / "hsr_visual_witness"
sys.path.insert(0, str(VISUAL))
import geometry


def read_json(path):
    return json.loads(path.read_bytes())


def pcd_member(room, visit, plane):
    return f"{room}/scene{visit}/planes/{plane}/merged_plane_clouds_ds002.pcd"


def table_member(room, visit):
    return f"{room}/scene{visit}/table.txt"


def decode_pcd(raw):
    """Read declared 32-byte PCL records through independent typed fields."""
    header, payload = raw.split(b"DATA binary\n", 1)
    count = int(re.search(rb"^POINTS (\d+)$", header, re.MULTILINE)[1])
    packed_type = np.dtype({"names": ("x","y","z","rgb"),
                            "formats": ("<f4","<f4","<f4","<u4"),
                            "offsets": (0,4,8,12), "itemsize": 32})
    if len(payload) < count*32 or any(payload[count*32:]):
        raise ValueError("A native cloud is truncated or has a nonzero trailer")
    records = np.frombuffer(payload, dtype=packed_type, count=count)
    xyz = np.column_stack([records[k] for k in ("x","y","z")]).astype(float)
    rgb_bytes = records["rgb"].copy().view("u1").reshape(count,4)
    return xyz, rgb_bytes[:,[2,1,0]]


def one_table(raw, plane):
    """The local grant contains a single table block with no other plane data."""
    blocks = raw.split(b"center:")[1:]
    return b"center:"+blocks[plane]


def historics(archive, room, old):
    text = archive.read(table_member(room,old))
    points = {}
    for member in archive.namelist():
        parts=member.split("/")
        if len(parts)!=5 or parts[:3]!=[room,f"scene{old}","planes"] or not member.endswith(".pcd"):
            continue
        p=int(parts[3])
        block=one_table(text,p).split(b"height:")[0]
        coords = re.findall(rb"[xyz]:\s*([^\s]+)", block)
        assert len(coords)==3
        points[p] = tuple(float(x) for x in coords)
    return points


class GrantStore:
    """Each episode's visible map starts empty and grows only after a grant."""
    def __init__(self, archive, visual, scratch):
        self.archive=archive
        self.visual=visual
        self.scratch=scratch
        self.features={}
        self.meta={}
        self.grants=0
        self.unique_input_points=0
        self.unique_candidates=0
        self.denials=0

    @lru_cache(maxsize=3)
    def earlier(self, room, visit):
        with np.load(self.visual/"candidates"/room/f"scene{visit}.npz") as f:
            return {k:f[k] for k in f.files}

    def day(self):
        return {}

    def get(self, visible, plane):
        if plane not in visible:
            self.denials+=1
            raise PermissionError(f"Support {plane} has no grant")
        return visible[plane]

    def open(self, visible, room, visit, plane):
        if plane in visible:
            raise RuntimeError("A purchased support was billed twice")
        self.grants+=1
        key=(room,visit,plane)
        if key not in self.features:
            self._read(key)
        visible[plane]=self.features[key]
        return self.meta[key]

    def _read(self,key):
        room,visit,plane=key
        member=pcd_member(room,visit,plane)
        entry=self.archive.getinfo(member)
        cloud=self.archive.read(entry)
        assert len(cloud)==entry.file_size and zlib.crc32(cloud)==entry.CRC
        block=one_table(self.archive.read(table_member(room,visit)),plane)
        with TemporaryDirectory(dir=self.scratch) as s:
            directory=Path(s)
            (directory/"granted.pcd").write_bytes(cloud)
            (directory/"table.txt").write_bytes(block)
            xyz,rgb=decode_pcd((directory/"granted.pcd").read_bytes())
            specs=geometry.planes((directory/"table.txt").read_bytes())
            assert len(specs)==1 and len(list(directory.iterdir()))==2
            found=geometry.proposals(xyz,rgb,specs[0])
        # The earlier all-geometry computation is accessible only to this checker.
        earlier=self.earlier(room,visit)
        global_positions=np.flatnonzero(earlier["plane"]==plane)
        assert len(global_positions)==len(found)
        sums=[]
        for global_idx,(source_ix,center,hist,extent) in zip(global_positions,found):
            a,b=earlier["offsets"][global_idx:global_idx+2]
            np.testing.assert_array_equal(earlier["ix"][a:b],source_ix)
            for field,value in (("center",center),("hist",hist),("shape",extent)):
                np.testing.assert_allclose(earlier[field][global_idx],value,atol=1.e-12,rtol=0)
            sums.append((source_ix,center,hist,extent))
        self.features[key]=sums
        self.meta[key]=dict(pcd_bytes=entry.compress_size,pcd_sha256=hashlib.sha256(cloud).hexdigest(),candidate_count=len(sums))
        self.unique_input_points+=len(xyz);self.unique_candidates+=len(found)


class MaskAudit:
    """Author annotations are evaluator-only and interpreted in native PCD row order."""
    def __init__(self,zipfile,store):
        self.archive=zipfile;self.store=store
        self.native_mask_count=0;self.native_index_count=0

    @lru_cache(maxsize=None)
    def masks(self,room,visit):
        raw={}
        all_names=set()
        prefix=f"{room}/scene{visit}/planes/"
        for member in self.archive.namelist():
            if not member.startswith(prefix) or not member.endswith("_GT.anno"):continue
            plane=int(member.split("/")[3]);native=member[:-len("_GT.anno")]+".pcd"
            xyz,_=decode_pcd(self.archive.read(native));receipts=[]
            for line in self.archive.read(member).decode().splitlines():
                word=line.split()
                if not word:continue
                flags=[i for i,w in enumerate(word) if w.lower() in ("true","false")]
                assert len(flags)==1
                j=flags[0]
                if word[j].lower()=="true":continue
                subset=np.unique(np.array([int(x) for i,x in enumerate(word[1:],1) if i!=j]))
                subset=subset[np.isfinite(xyz[subset]).all(axis=1)]
                if len(subset)<32:continue
                name=word[0];all_names.add(name)
                receipts.append((name,frozenset(subset.tolist()),np.median(xyz[subset,:2],axis=0)))
                self.native_mask_count+=1;self.native_index_count+=len(subset)
            raw[plane]=receipts
        return all_names,raw

    @lru_cache(maxsize=None)
    def matches(self,room,visit,plane,local):
        authorized=self.store.features[(room,visit,plane)][local]
        ids=set(authorized[0].tolist());center=authorized[1];accepted=set()
        _,raw=self.masks(room,visit)
        for name,truth,ref in raw.get(plane,[]):
            if math.dist(center,ref)>.10:continue
            common=len(truth.intersection(ids))
            if 2*common>=len(ids) and 10*common>=len(truth):accepted.add(name)
        return accepted

    def grade(self,room,visit,name,row):
        same_day = name in self.masks(room,visit)[0]
        if row["answer"]=="current":
            p=row["pick"]
            found=self.matches(room,visit,p["plane"],p["local"])
            return "correct" if name in found else "different_name" if found else "unsupported"
        assert row["pick"] is None
        if row["answer"]=="gone":return "gone_refuted" if same_day else "gone_unadjudicated"
        return "unknown_witnessed" if same_day else "unknown_unwitnessed"


def distances_to_gallery(hist,extent,cards):
    if not cards:return np.empty((len(hist),0))
    reference_h=np.asarray([c["h"] for c in cards]);reference_s=np.asarray([c["s"] for c in cards])
    # Equivalent to the locked cosine Hellinger distance for the unit root histograms.
    color=np.sqrt(np.clip(1.-hist@reference_h.T,0.,1.))
    shape=np.abs(np.log(extent[:,None,:]+.02)-np.log(reference_s[None,:,:]+.02))
    shape=np.clip(shape/math.log(3.),0.,1.).mean(axis=2)
    return .65*color+.35*shape


class Reader:
    def __init__(self,room,gallery):
        self.room=room
        training=[r for f in sorted(gallery.glob("*.json")) if f.stem!=room for r in read_json(f)]
        self.training=training;self.names=np.array([r["name"] for r in training])
        self.gallery_dist={}

    def on_plane(self,visit,plane,name,template,features):
        if not features:return []
        coords=np.stack([r[1] for r in features])
        hist=np.stack([r[2] for r in features]);extent=np.stack([r[3] for r in features])
        key=(visit,plane)
        if key not in self.gallery_dist:self.gallery_dist[key]=distances_to_gallery(hist,extent,self.training)
        external=self.gallery_dist[key]
        mask=self.names==name
        own=distances_to_gallery(hist,extent,[template])[:,0]
        if mask.any():own=np.minimum(own,np.min(external[:,mask],axis=1))
        other=np.min(external[:,~mask],axis=1)
        blended=own+.30*np.maximum(0.,.15-(other-own))
        return [(value,plane,i,coords[i]) for i,value in enumerate(blended)]

    def score(self,name,template,store,visible,visit):
        candidates=[]
        for plane in sorted(visible):
            candidates.extend(self.on_plane(visit,plane,name,template,store.get(visible,plane)))
        if not candidates:return None
        best=min(candidates,key=lambda x:(x[0],x[1],x[2]))
        cost,p,i,xy=best
        runner=min((r[0] for r in candidates if math.dist(r[3],xy)>=.10),default=cost+.15)
        conf=cost+.20*max(0.,.15-(runner-cost))
        return dict(plane=p,local=i,xy=xy,score=cost,confidence=conf)


def check_pick(calculated, observed):
    if calculated is None:
        assert observed is None
        return
    assert observed is not None
    assert (calculated["plane"],calculated["local"])==(observed["plane"],observed["local"])
    np.testing.assert_allclose(calculated["xy"],observed["xy"],atol=2.e-7,rtol=0)
    for key in ("score","confidence"):
        np.testing.assert_allclose(calculated[key],observed[key],atol=2.e-7,rtol=0)


def audit_episode(ep,arm,cut,store,reader,old_cards,centers,skip=None):
    old=ep["old"];room=ep["room"]
    names=sorted(old_cards)
    assert sorted(ep["names"])==names and len(ep["dates"])==3
    old_ref={n:(old,old_cards[n]["plane"],-1) for n in names}
    appearance=dict(old_ref);route=dict(old_ref);active={n:True for n in names}
    history={};counts=Counter()
    for date in ep["dates"]:
        visit,lag=date["visit"],date["lag"];prefix=lag==1
        assert visit==old+lag
        if arm in {"fresh","one","all"}:
            appearance=dict(old_ref);route=dict(old_ref)
        own={n:[] for n in names};hits={};how={}
        templates={}
        for n in names:
            ref=appearance[n]
            assert tuple(date["rows"][n]["source"])==ref
            assert date["rows"][n]["prior_plane"]==route[n][1]
            if "route_source" in date["rows"][n]:assert tuple(date["rows"][n]["route_source"])==route[n]
            assert date["rows"][n]["active"]==active[n]
            templates[n]=old_cards[n] if ref[2]==-1 else history[(n,ref)]
        orders={n:sorted(centers,key=lambda p:(math.dist(centers[p],centers[route[n][1]]),p)) for n in names}
        visible=store.day();purchased=set();used_bytes=0
        limit=1 if prefix or arm in {"one","all"} else 2
        assert len(date["rounds"])<=limit
        for turn in range(limit):
            all_survey=arm=="all" and not prefix
            requests={}
            if not all_survey:
                for n in names:
                    if active[n] and n not in hits:
                        nxt=next((p for p in orders[n] if p not in purchased),None)
                        if nxt is not None:requests[n]=nxt
            survey=sorted(centers) if all_survey else []
            grants=sorted(set(survey+list(requests.values())))
            if not grants:
                assert turn==len(date["rounds"])
                break
            r=date["rounds"][turn]
            assert requests==r["requests"] and survey==r.get("survey",[]) and grants==sorted(r["grants"])
            assert not (set(grants)&purchased)
            for n,p in requests.items():own[n].append(p)
            audited={x["plane"]:x for x in r["actual"]}
            for p in grants:
                try:
                    store.get(visible,p)
                except PermissionError:
                    pass
                else:
                    raise AssertionError("Native broker exposed an unread support")
                meta=store.open(visible,room,visit,p)
                for k,v in meta.items():assert audited[p][k]==v
                used_bytes+=meta["pcd_bytes"]
            assert set(audited)==set(grants)
            purchased.update(grants)
            for n in names:
                if n in hits or (not active[n] and arm=="gone"):continue
                best=reader.score(n,templates[n],store,visible,visit)
                if best is not None and best["confidence"]<=cut:
                    hits[n]=best
                    how[n]="all" if all_survey else "own" if requests.get(n)==best["plane"] else "peer"
            counts["grants"]+=len(grants);counts["nominal_requests"]+=len(requests)
        assert sorted(purchased)==sorted(date["opened"])
        assert used_bytes==date["pcd_bytes"]
        assert date["table_bytes"]==(store.archive.getinfo(table_member(room,visit)).compress_size if purchased else 0)
        for n in names:
            row=date["rows"][n];expected=hits.get(n)
            check_pick(expected,row["pick"])
            assert row["asked"]==own[n] and row["how"]==how.get(n)
            if expected is None:
                predicted="gone" if arm=="gone" and not active[n] else "open"
                assert row["answer"]==predicted
            else:
                assert row["answer"]=="current"
                ref=(visit,expected["plane"],expected["local"])
                bundle=store.get(visible,expected["plane"])[expected["local"]]
                history[(n,ref)]={"h":bundle[2],"s":bundle[3]}
                if skip!=(lag,n):
                    if arm in {"scope","gone","dormant","position_only"}:route[n]=ref
                    if arm in {"scope","gone","dormant","appearance_only"}:appearance[n]=ref
                if arm=="dormant":active[n]=True
            if prefix and n not in hits and arm in {"gone","dormant"}:active[n]=False
            assert tuple(row["next_source"])==appearance[n]
            assert tuple(row["next_route_source"])==route[n]
            assert row["wrote"]==(expected is not None and arm not in {"fresh","one","all"} and skip!=(lag,n))
            counts["decisions"]+=1;counts["signed"]+=int(expected is not None)
        counts["days"]+=1
    return counts


def per_scope_grade(ep,grade):
    room=ep["room"];pfx=ep["dates"][0];names=ep["names"]
    missing={n for n in names if pfx["rows"][n]["pick"] is None}
    start_truth=grade.masks(room,pfx["visit"])[1]
    detectable={g[0] for p in pfx["opened"] for g in start_truth.get(p,[])}
    original_missing=set(names)-detectable
    scopes=defaultdict(Counter)
    for date in ep["dates"]:
        for name,row in date["rows"].items():
            state=grade.grade(room,date["visit"],name,row)
            if date["lag"]==1:scopes["initial"][state]+=1;continue
            scopes["all"][state]+=1
            if name in missing:scopes["prefix_unresolved"][state]+=1
            if name in original_missing:scopes["annotation_prefix_miss"][state]+=1
    return scopes


def native_history(archive,visual):
    """Verify every dated source card and other-room gallery against labeled source time."""
    def pack(r):
        return (r["name"],r["plane"],r["n"],*r["xy"],*r["h"],*r["s"])
    native_masks=0;dated_jobs=0;tables=0
    for gallery in sorted((visual/"library").glob("*.json")):
        room=gallery.stem
        by_date={}
        for file in archive.namelist():
            if not file.startswith(room+"/") or not file.endswith("/table.txt"):continue
            visit=int(file.split("/")[1][5:]);table=archive.read(file);records=[];tables+=1
            files=sorted(k for k in archive.namelist() if k.startswith(f"{room}/scene{visit}/planes/") and k.endswith("_GT.anno"))
            for ann in files:
                p=int(ann.split("/")[3])
                xyz,rgb=decode_pcd(archive.read(pcd_member(room,visit,p)))
                support=geometry.planes(one_table(table,p))[0]
                for row in archive.read(ann).decode().splitlines():
                    toks=row.split()
                    if not toks or "true" in (t.lower() for t in toks):continue
                    ix=np.array(sorted({int(t) for t in toks[1:] if t.lower()!="false"}))
                    ix=ix[np.isfinite(xyz[ix]).all(1)]
                    if len(ix)<32:continue
                    pts=xyz[ix];spec=geometry.above(pts,support)
                    position,h,s=geometry.features(pts,geometry.rgb_to_hsv(rgb[ix].astype(float)/255),spec)
                    records.append(dict(name=toks[0],plane=p,n=len(ix),xy=position.tolist(),h=h.tolist(),s=s.tolist()))
            native_masks+=len(records);by_date[visit]=records
        assert Counter(pack(c) for records in by_date.values() for c in records)==Counter(pack(c) for c in read_json(gallery))
        for dispatch in (visual/"dispatch"/room).glob("*.json"):
            old,_=map(int,dispatch.stem.split("_"));origins={}
            for rec in sorted(by_date[old],key=lambda r:(-r["n"],r["plane"])):
                origins.setdefault(rec["name"],rec)
            expected={pack(c) for c in origins.values()}
            loaded=read_json(dispatch);assert len(loaded)==len(expected)==len(set(pack(c) for c in loaded))
            assert expected=={pack(c) for c in loaded}
            dated_jobs+=len(expected)
    return dict(rooms=len(list((visual/"library").glob("*.json"))),visits=tables,
                other_room_gallery_masks=native_masks,original_dated_dispatch_jobs=dated_jobs)



class FileGuard:
    """CPython audit hook denying every actor file open outside the signed round."""
    def __init__(self):
        self.permitted=None
        self.opened=Counter()
        self.denied=0
        sys.addaudithook(self.check)

    def check(self,event,args):
        if self.permitted is None:return
        if event in {"os.listdir","os.scandir"}:
            raise PermissionError("No directory enumeration during dated action")
        if event!="open":return
        name=args[0]
        if isinstance(name,int) or name not in self.permitted:
            self.denied+=1
            raise PermissionError(f"Path outside current round grant: {name}")
        self.opened[name]+=1


def physical_replay(args,traces):
    """Execute the production actor with only historical cards, dated grants and gallery.

    Files are hard-linked into a fresh cohort-specific root only when an expected
    request is observed. During each purchase only that round's files can be
    opened. Immediately afterwards all linked files are removed. An audit hook
    also denies all other local file reads throughout execution of the actor.
    """
    import broker
    import replay
    manifest=read_json(args.work/"provider_metadata.json")
    root_geometry=args.visual/"current_geometry"
    cache={}
    guard=FileGuard()
    counts=Counter()
    tested=set()
    for room,old,cards,route,_,cuts in replay.population(args.visual,args.work):
        tested.add(room)
        training=[v for file in sorted((args.visual/"library").glob("*.json"))
                  if file.stem!=room for v in read_json(file)]
        cases=[(threshold,arm,None,traces["runs"][f"{threshold}|{arm}|{room}|{old}"])
               for threshold in ("0.8","0.9") for arm in replay.ARMS]
        cases.extend(("0.8","scope",(x["name"],x["lag"]),x["episode"])
                     for x in traces["interventions"] if x["room"]==room and x["old"]==old)
        for level,arm,skip,expected in cases:
            allowed={f"{room}/{d['visit']}/{p}" for d in expected["dates"] for p in d["opened"]}
            with TemporaryDirectory(dir=args.scratch) as tmp:
                root=Path(tmp);raw=root/"native"
                metadata={k:manifest[k] for k in allowed}
                (root/"provider_metadata.json").write_text(json.dumps(metadata))
                service=broker.NativeBroker(root,raw,allowlist=allowed)
                service.cache=cache
                active_dates=iter(expected["dates"])
                def day_facility(query_room,date):
                    expected_day=next(active_dates)
                    assert (query_room,date)==(room,expected_day["visit"])
                    day=service.day(room,date)
                    native_purchase=day.purchase
                    planned=iter(expected_day["rounds"])
                    def pay(requests,survey=()):
                        step=next(planned)
                        assert requests==step["requests"] and list(survey)==step["survey"]
                        planes=sorted(set(requests.values())|set(survey))
                        assert planes==step["grants"]
                        paths=[]
                        for plane in planes:
                            k=f"{room}/{date}/{plane}";member=metadata[k]["member"]
                            for target,source in ((raw/member,root_geometry/member),
                                                  (root/"support_geometry"/(k+".json"),args.work/"support_geometry"/(k+".json"))):
                                assert not target.exists()
                                target.parent.mkdir(parents=True,exist_ok=True)
                                os.link(source,target);paths.append(str(target))
                        guard.permitted=set(paths)
                        before=guard.opened.copy()
                        try:
                            native_purchase(requests,survey)
                            assert guard.opened-before==Counter(paths)
                        finally:
                            guard.permitted=set()
                            for target in paths:os.unlink(target)
                        counts["verified_raw_opens"]+=len(planes)
                        counts["verified_single_support_geometry_opens"]+=len(planes)
                        counts["rounds"]+=1
                    class Observations:
                        __slots__=()
                        spent=property(lambda self:day.spent)
                        cache=property(lambda self:day.cache)
                        table_bytes=property(lambda self:day.table_bytes)
                        rounds=property(lambda self:day.rounds)
                        purchase=staticmethod(pay)
                    return Observations()
                assert not (raw.exists() or (root/"support_geometry").exists())
                blocked=next(k for k in manifest if k not in allowed)
                off_room,off_date,off_plane=blocked.split("/")
                try:
                    service._read(off_room,int(off_date),int(off_plane))
                except PermissionError:counts["out_of_manifest_denials"]+=1
                else:raise AssertionError("Unpermitted native file was obtainable")
                guard.permitted=set()
                try:
                    for probe in (args.archive,args.visual/"evaluation",args.visual/"library"/(room+".json"),
                                  root_geometry/manifest[blocked]["member"],args.work/"provider_metadata.json"):
                        try:open(probe,"rb").close()
                        except PermissionError:pass
                        else:raise AssertionError("Observation-rights probe unexpectedly opened")
                    reader=replay.Visual(training)
                    got=replay.instance(room,old,cards,route,day_facility,reader,cuts[level],arm,skip=skip)
                finally:
                    guard.permitted=None
                assert all(x.is_dir() for x in raw.rglob("*"))
                assert all(x.is_dir() for x in (root/"support_geometry").rglob("*"))
                assert got==expected, (room,old,arm)
                counts["equal_full_episodes"]+=1
                counts["equal_intervention_episodes" if skip else "equal_policy_episodes"]+=1
                counts["verified_observation_dates"]+=len(got["dates"])
                counts["outputs"]+=sum(len(x["rows"]) for x in got["dates"])
    counts["audited_folds"]=len(tested)
    counts["prohibited_external_file_open_denials"]=guard.denied
    assert len(tested)==5 and counts["equal_full_episodes"]==len(traces["runs"])+len(traces["interventions"])
    return dict(counts)


def intervention_check(traces,verifier):
    """Recalculate selected causal read, signature and current-correctness effects."""
    effects=defaultdict(Counter)
    selected=set()
    def signature(row):
        pick=row["pick"]
        return row["answer"] if pick is None else (pick["plane"],pick["local"])
    for intervention in traces["interventions"]:
        room=intervention["room"];old=intervention["old"];name=intervention["name"];lag=intervention["lag"]
        event=(room,old,name,lag)
        assert event not in selected;selected.add(event)
        base=traces["runs"][intervention["baseline"]]["dates"];changed=intervention["episode"]["dates"]
        assert all(a==b for a,b in zip(base[:lag-1],changed[:lag-1]))
        at=base[lag-1];twin=changed[lag-1]
        assert all(v==twin[k] for k,v in at.items() if k!="rows")
        assert all(v==twin["rows"][n] for n,v in at["rows"].items() if n!=name)
        hit=at["rows"][name];ablated=twin["rows"][name]
        assert hit["wrote"] and not ablated["wrote"]
        assert all(v==ablated[k] for k,v in hit.items() if k not in {"wrote","next_source","next_route_source"})
        truth=verifier.grade(room,at["visit"],name,hit)
        effect=Counter(writes=1);changed_bits=defaultdict(bool)
        wrong={}
        if truth=="different_name":
            pick=hit["pick"]
            wrong=verifier.matches(room,at["visit"],pick["plane"],pick["local"])
        for j,(d,e) in enumerate(zip(base[lag:],changed[lag:])):
            x=d["rows"][name];y=e["rows"][name];visit=d["visit"]
            req=x["asked"][:1]!=y["asked"][:1]
            pooled=d["opened"]!=e["opened"]
            if j==0:
                effect["next_first_target_request_changed"]+=req
                effect["next_target_priority_plane_changed"]+=x["prior_plane"]!=y["prior_plane"]
                effect["next_target_route_source_changed"]+=x["route_source"]!=y["route_source"]
                effect["next_pooled_surface_set_changed"]+=pooled
                effect["next_target_signature_changed"]+=signature(x)!=signature(y)
                effect["next_target_memory_source_changed"]+=x["source"]!=y["source"]
            changed_bits["first_request"]|=req;changed_bits["pooled_set"]|=pooled
            changed_bits["target_signature"]|=signature(x)!=signature(y)
            effect["suffix_target_dates"]+=1
            effect["suffix_pooled_reads_original_minus_suppressed"]+=len(d["opened"])-len(e["opened"])
            for agent_name,a in d["rows"].items():
                b=e["rows"][agent_name];kind="target" if agent_name==name else "peer"
                a_state=verifier.grade(room,visit,agent_name,a);b_state=verifier.grade(room,visit,agent_name,b)
                ac=a_state=="correct";bc=b_state=="correct"
                changed_bits[kind+"_correctness"]|=ac!=bc
                changed_bits["cohort_signature"]|=signature(a)!=signature(b)
                effect[f"suffix_{kind}_outputs"]+=1
                effect[f"suffix_{kind}_original_only_correct"]+=ac and not bc
                effect[f"suffix_{kind}_suppressed_only_correct"]+=bc and not ac
                effect[f"suffix_{kind}_original_only_signed"]+=a["pick"] is not None and b["pick"] is None
                effect[f"suffix_{kind}_suppressed_only_signed"]+=a["pick"] is None and b["pick"] is not None
                if kind!="target":continue
                effect[f"suffix_target_transition_{a_state}_to_{b_state}"]+=1
                if j==0:
                    effect[f"next_target_transition_{a_state}_to_{b_state}"]+=1
                    effect["next_target_original_only_correct"]+=ac and not bc
                    effect["next_target_suppressed_only_correct"]+=bc and not ac
                if wrong:
                    def repeated(row):
                        q=row["pick"]
                        return False if q is None else bool(wrong & verifier.matches(room,visit,q["plane"],q["local"]))
                    cat={(True,True):"both",(False,True):"suppressed_only",(True,False):"original_only",
                         (False,False):"neither"}[repeated(a),repeated(b)]
                    effect["suffix_repeated_original_wrong_name_"+cat]+=1
                    if j==0:effect["next_repeated_original_wrong_name_"+cat]+=1
        for k,v in changed_bits.items():effect["interventions_changing_suffix_"+k]+=v
        effects[truth].update(effect);effects["all"].update(effect)
    expected={(ep["room"],ep["old"],n,d["lag"]) for k,ep in traces["runs"].items() if k.startswith("0.8|scope|")
              for d in ep["dates"][:2] for n,v in d["rows"].items() if v["wrote"]}
    assert expected==selected
    return effects


def compare_tables(reference,groups,effects):
    comparisons=0
    for k,slices in groups.items():
        q,arm=k.split("|")
        primary=reference["thresholds"][q]["arms"][arm]
        for scope,vals in slices.items():
            reported=primary["common_prefix"] if scope=="initial" else primary["future"][scope]
            for label in ("correct","different_name","unsupported","unknown_witnessed","unknown_unwitnessed","gone_refuted","gone_unadjudicated"):
                assert vals[label]==reported.get(label,0),(q,arm,scope,label,vals[label],reported.get(label,0))
                comparisons+=1
            assert sum(vals.values())==reported["jobs"]
            comparisons+=1
    for k,v in effects.items():
        main=reference["single_write_ablation"][k]
        assert set(main)==set(v),(k,set(main)^set(v))
        for metric,value in v.items():
            assert main[metric]==value,(k,metric)
            comparisons+=1
    return comparisons



def audit(args):
    with args.archive.open("rb") as archive_stream:
        h=hashlib.md5()
        for block in iter(lambda:archive_stream.read(8<<20),b""):h.update(block)
        digest=h.hexdigest()
    assert digest=="76b5f6e899fe30d2d7830507e6d05410"
    trace_bytes=args.trace.read_bytes();traces=json.loads(gzip.decompress(trace_bytes))
    thresholds=read_json(VISUAL/"results.json")["calibration_cutoffs"]
    readers={r:Reader(r,args.visual/"library") for r in thresholds}
    cards={}
    for r in thresholds:
        for f in (args.visual/"dispatch"/r).glob("*.json"):
            old=int(f.stem.split("_")[0]);cards[(r,old)]={x["name"]:x for x in read_json(f)}
    counts=Counter();groups=defaultdict(lambda:defaultdict(Counter));native_amount=Counter()
    with ZipFile(args.archive) as z:
        store=GrantStore(z,args.visual,args.scratch)
        for k,ep in traces["runs"].items():
            level,arm,room,age=k.split("|");old=int(age)
            centers=historics(z,room,old)
            actual=audit_episode(ep,arm,thresholds[room]["fused"][level],store,readers[room],cards[room,old],centers)
            counts.update(actual)
        for intervention in traces["interventions"]:
            level,arm,room,age=intervention["baseline"].split("|");old=int(age)
            assert room==intervention["room"] and old==intervention["old"] and arm=="scope"
            ep=intervention["episode"];skip=(intervention["lag"],intervention["name"])
            counts.update(audit_episode(ep,arm,thresholds[room]["fused"][level],store,readers[room],
                                        cards[room,old],historics(z,room,old),skip=skip))
        # The independent actor had no references to the evaluator or the original annotations.
        verifier=MaskAudit(z,store)
        for k,ep in traces["runs"].items():
            level,arm,_,_=k.split("|")
            for scope,values in per_scope_grade(ep,verifier).items():groups[level+"|"+arm][scope].update(values)
        for row in traces["interventions"]:
            for scope,values in per_scope_grade(row["episode"],verifier).items():
                if scope in ("initial","all"):native_amount.update(values)
        effects=intervention_check(traces,verifier)
        checks=dict(source_archive_md5=digest,historical_provenance=native_history(z,args.visual),native_grants=store.grants,verified_pregrant_denials=store.denials,
                    individually_isolated_clouds=len(store.features),native_source_points=store.unique_input_points,
                    native_checked_proposal_masks=store.unique_candidates,original_annotation_masks=verifier.native_mask_count,
                    original_annotation_point_indices=verifier.native_index_count)
    reference=read_json(args.summary)
    assert reference["source_trace_sha256"]==hashlib.sha256(trace_bytes).hexdigest()
    compared=compare_tables(reference,groups,effects)
    physical=physical_replay(args,traces)
    return dict(primary_result_fields_identical=compared,physical_isolation=physical,sealed_trace_sha256=hashlib.sha256(trace_bytes).hexdigest(),runs=len(traces["runs"]),
                interventions=len(traces["interventions"]),replayed=dict(counts),source_checks=checks,
                per_policy_native_grades=groups,intervention_native_grades=dict(native_amount))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace",type=Path,default=Path("/tmp/hsr-closed-1201/traces.json.gz"))
    parser.add_argument("--work",type=Path,default=Path("/tmp/hsr-closed-1201"))
    parser.add_argument("--summary",type=Path,default=HERE/"results.json")
    parser.add_argument("--archive",type=Path,default=Path("/tmp/obchange-native/alias-final.zip"))
    parser.add_argument("--visual",type=Path,default=Path("/tmp/hsr-visual-1201"))
    parser.add_argument("--scratch",type=Path,default=Path("/tmp"))
    parser.add_argument("--output",type=Path,required=True)
    options=parser.parse_args();summary=audit(options)
    options.output.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if "grades" not in k},sort_keys=True))
