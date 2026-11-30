"""Prospectively specified native-receipt, real-topology and exact-control benchmarks."""
import argparse
from collections import deque
from hashlib import sha1,sha256
from heapq import heappop,heappush
import json
import math
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PIN="589d091b111333f9e9f9d6cfd021b2eb68435925"
def var(i):return ["v",i]
def gate(op,*args):return [op,*args]
def neg(a):return gate("not",a)
def digest(x):return sha256(x.encode()).hexdigest()
def first(flag,chosen):
    return gate("or",*(gate("and",*map(neg,flag[:i]),bit) for i,bit in enumerate(flag) if i in chosen))
def p(n,expr,receipts,want=True,groups=(),domain=()):
    return dict(n=n,expr=expr,wanted=int(want),receipts=sorted(receipts),groups=[list(v) for v in groups],domain=list(domain))
def append(out,kind,title,prob,**meta):
    out.append(dict(source=kind,menu=title,problem=prob,**meta))
def native(out,folder):
    checks=[]
    for i in range(0,320,16):
        path=folder/f"layout_{i:03}.json"
        checks.append(sha256(path.read_bytes()).hexdigest())
        data=json.loads(path.read_bytes())
        for key,row in data["rows"].items():
            readings={}
            for event in row["receipts"]:
                for bit,value in enumerate(event["bits"]):
                    if value in (0,1):
                        v=2*(int(event["floor"])-1)+bit+1
                        readings[v]=[v,v,value]
            floor=[gate("or",var(2*j+1),var(2*j+2)) for j in range(3)]
            order=floor if key.startswith("up") else floor[::-1]
            origin=1 if key.startswith("up") else 5
            menus=[("first_origin",first(order,{0}),[]),("last_destination",first(order[::-1],{0}),[]),
                   ("two_alarm_floors",gate("k",2,*floor),[]),("two_named_origin",gate("k",2,*floor),[[origin]])]
            for name,expr,groups in menus:
                for wanted in (0,1):
                    append(out,"native",name,p(6,expr,readings.values(),wanted,groups),layout=i,branch=key,physical_service=bool(row["service"]))
    return checks
def shortest(graph,start):
    d={start:0.};q=[(0.,start)];prev={}
    while q:
        cost,v=heappop(q)
        if cost!=d[v]:continue
        for u,w in sorted(graph[v].items()):
            if cost+w<d.get(u,math.inf):
                d[u]=cost+w;prev[u]=v;heappush(q,(d[u],u))
    return d,prev
def load_graph(checkout,scan):
    raw=(checkout/"connectivity"/(scan+"_connectivity.json")).read_bytes()
    listed=subprocess.check_output(["git","-C",str(checkout),"rev-parse",PIN+":connectivity/"+scan+"_connectivity.json"],text=True).strip()
    assert sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==listed
    r=json.loads(raw); xyz={i:tuple(v["pose"][a] for a in (3,7,11)) for i,v in enumerate(r) if v["included"]}
    g={i:{j:math.dist(xyz[i],xyz[j]) for j,val in enumerate(r[i]["unobstructed"])
          if val and j in xyz and r[j]["unobstructed"][i]} for i in xyz}
    comps=[];unseen=set(g)
    while unseen:
        d,_=shortest(g,min(unseen)); comp=set(d);comps.append(comp);unseen-=comp
    comp=min(comps,key=lambda x:(-len(x),min(x)));g={v:g[v] for v in sorted(comp)};zs={v:xyz[v][2] for v in g}
    return g,zs
def large(out,checkout):
    listing=subprocess.check_output(["git","-C",str(checkout),"show",PIN+":connectivity/scans.txt"],text=True).splitlines()
    scans=sorted(listing,key=lambda s:digest("minimum-patrol-17/"+s))
    catalog=[]
    for scan in scans:
        graph,z=load_graph(checkout,scan)
        band=lambda v:math.floor((z[v]-min(z.values()))/2.5)
        if len(graph)<64 or len({band(v) for v in graph})<2:continue
        sid=len(catalog);anchor=min(graph,key=lambda v:digest(f"{scan}/{v}/anchor"))
        # Start with a visit to the most separated elevation band, then fill the scheduled tour.
        newband=max(graph,key=lambda v:(abs(band(v)-band(anchor)),digest(f"{scan}/{v}/height")))
        stations=[anchor,newband]+sorted(graph.keys()-{anchor,newband},key=lambda v:digest(f"{scan}/{v}/tour"))[:30]
        catalog.append(dict(ordinal=sid,vertices=len(graph),edges=sum(map(len,graph.values()))//2,
                            measured_elevation_bands=len({band(v) for v in graph})))
        for k in (4,8,16,32):
            route=stations[:k]
            travel=sum(shortest(graph,u)[0][v] for u,v in zip(route,route[1:]))
            # Distinct variable IDs follow source vertex ordering, preserving station-to-receipt identities.
            perm={v:j for j,v in enumerate(sorted(route))}
            l=[2*perm[v]+1 for v in route];right=[a+1 for a in l]
            ones=[var(a) for a in l];pairs=[gate("or",var(a),var(b)) for a,b in zip(l,right)]
            supervisor=2*k+1
            temporal=gate("and",first(ones,set(range(k//2))),first(ones[::-1],set(range(k//2))))
            for name,expr,n,domain in [
                ("either_instrument",gate("and",*pairs),2*k,[]),
                ("majority",gate("k",k//2+1,*ones),2*k,[]),
                ("first_and_last",temporal,2*k,[]),
                ("mixed_supervisor",gate("or",var(supervisor),gate("and",*pairs)),supervisor,[]),
                ("itinerary",gate("and",*ones),2*k,[[-l[t],l[t-1]] for t in range(1,k)])]:
                for stress in (False,True):
                    order=[supervisor]+list(range(1,2*k+1)) if n==supervisor else list(range(1,n+1))
                    rec=[[rid,x,1] for rid,x in enumerate(order)]
                    groups=[]
                    if stress:
                        missing=set(l[1::5])
                        rec=[r for r in rec if r[1] not in missing]
                        conflicting=set(right[2::7])
                        rec += [[n+idx+1,x,0] for idx,x in enumerate(sorted(conflicting))]
                        # A source remains mandatory even if absent or quarantined; this blocks the signature.
                        marker=l[1] if name=="itinerary" else right[2] if name=="majority" else right[0]
                        groups=[[order.index(marker)]]
                    append(out,"topology",name,p(n,expr,rec,True,groups,domain),building=sid,k=k,stress=stress,
                           elevation_bands=len({band(v) for v in route}),itinerary_m=round(travel,3))
        if len(catalog)==4:break
    assert len(catalog)==4
    return catalog
def controls(out):
    examples=[
        ("duplicate_tie",p(2,var(1),[[0,1,1],[1,1,1],[2,2,1]],True,[[1,2]])),
        ("missing_explicit",p(1,var(1),[[0,1,1]],True,[[1]])),
        ("conflicting_explicit",p(2,var(2),[[0,1,1],[1,1,0],[2,2,1]],True,[[0]])),
        ("inconsistent_background",p(2,var(1),[[0,1,1],[1,2,0]],True,domain=[[-1,2]])),
        ("tautology",p(2,gate("or",var(2),neg(var(2))),[])),
        ("greedy_long",p(4,gate("or",var(1),gate("and",var(2),var(3),var(4))),[[i,i+1,1] for i in range(4)])),
        ("unsettled_conflict",p(1,var(1),[[0,1,1],[1,1,0]])),
        ("opposite_forced",p(1,var(1),[[0,1,0]]))]
    for name,case in examples:append(out,"control",name,case)
if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("native",type=Path);q.add_argument("map",type=Path);q.add_argument("output",type=Path)
    a=q.parse_args();items=[];hashes=native(items,a.native);buildings=large(items,a.map);controls(items)
    with a.output.open("x") as f:json.dump(dict(cases=items,native_file_sha256=hashes,buildings=buildings),f,separators=(",",":"));f.write("\n")
