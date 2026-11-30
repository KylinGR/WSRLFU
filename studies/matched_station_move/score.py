"""Freeze a single neutral calibration, then test the four population action directions."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from policy import CELLS,GEOMS,METRICS,policy_values

HERE=Path(__file__).resolve().parent
HEIGHTS=(2.4,2.7,3.)
RESAMPLES=20000
RATE_MULT=13/8


def digest(p):return sha256(p.read_bytes()).hexdigest()


def dump(p,x):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");tmp.replace(p)


def load(stage):
    f=json.loads((HERE/"freeze.json").read_text());assert all(digest(HERE/n)==h for n,h in f["local_sources"].items())
    count,seed={"fit":(60,1251910001),"test":(240,1251920001)}[stage]
    paths=sorted((HERE/(stage+"_raw")).glob("layout_*.json"));assert len(paths)==count,(stage,len(paths),count)
    ds=[];hashes={}
    for i,path in enumerate(paths):
        d=json.loads(path.read_bytes());c=d["config"]
        assert c["seed"]==seed+i and c["height"]==HEIGHTS[i%3]
        assert path.with_suffix(".npz").exists();ds.append(d);hashes[path.name]=digest(path)
    return ds,hashes


def neutral(ds):
    prices=[];fail=0
    for sample in ds:
        for g in GEOMS:
            rows=sample["geometries"][g]
            prices.append([rows["A|"]["seconds"]-rows["|"]["seconds"],rows["|A"]["seconds"]-rows["A|"]["seconds"]])
            fail+=sum(not rows[t]["service"] for t in ("|","A|","|A"))
    c,k=np.mean(prices,axis=0)
    return float(c),float(k),int(fail)


def fit():
    ds,hashes=load("fit");c,k,fail=neutral(ds)
    art=dict(hashes=hashes,neutral_c=c,neutral_K=k,neutral_incomplete_branches=fail,x=RATE_MULT,valid=c>0 and k>0)
    if art["valid"]:
        p=RATE_MULT*c/(k+RATE_MULT*c);art["p"]=p;chosen={}
        for geom,ct in CELLS:
            names,v=policy_values(ds,geom,ct);m=((1-p)*v[:,:,0,0]+p*v[:,:,1,0]).mean(0)
            pick0=int(np.argmin(np.round(m[:2],10)));pick1=2+int(np.argmin(np.round(m[2:],10)))
            chosen[f"{geom}_{ct}"]=dict(pass_rule=names[pick0],start_rule=names[pick1],fit_pass_loss=float(m[pick0]),fit_start_loss=float(m[pick1]),
                fit_optimal_class_margin=float(m[pick1]-m[pick0]))
        art["chosen"]=chosen
    path=HERE/"fit.json";dump(path,art)
    (HERE/"fit.sha256").write_text(digest(path)+"  fit.json\n")
    print({k:v for k,v in art.items() if k not in ("hashes","chosen")},flush=True)


def bootdiff(all_diff):
    heights=[all_diff[g::3] for g in range(3)]
    n,len_group=len(all_diff),len(heights[0]);assert n==3*len_group
    rng=np.random.default_rng(1251930001)
    b=sum(rng.multinomial(len_group,np.ones(len_group)/len_group,size=RESAMPLES)@v for v in heights)/n
    se=np.sqrt(sum(var.var(0,ddof=1)/len_group for var in heights))/3
    valid=se>1.e-10
    z=np.abs((b[:,valid]-all_diff.mean(0)[valid])/se[valid])
    cutoff=float(np.quantile(z.max(1),.95)) if np.any(valid) else 0.
    vals=all_diff.mean(0);return vals,np.where(valid,se,0)*cutoff,cutoff


def project(pair,i0,i1):
    return float(pair[i0:i1].reshape(-1,2).max(1).min())


def evaluate():
    assert digest(HERE/"fit.json")==(HERE/"fit.sha256").read_text().split()[0]
    fitted=json.loads((HERE/"fit.json").read_text());assert fitted["valid"]
    ds,hashes=load("test");p=fitted["p"];all_d=[];info=[];res={};end=0
    for geom,ct in CELLS:
        name=geom+"_"+ct;names,arr=policy_values(ds,geom,ct)
        v=(1-p)*arr[:,:,0]+p*arr[:,:,1];mean=v.mean(0)
        diff=(v[:,2:,None,0]-v[:,None,:2,0]).reshape(len(ds),-1)
        start,end=end,end+diff.shape[1];all_d.append(diff);info.append((name,start,end))
        picked=fitted["chosen"][name];fpass=names.index(picked["pass_rule"]);fstart=names.index(picked["start_rule"])
        opass=int(mean[:2,0].argmin());ostart=2+int(mean[2:,0].argmin())
        res[name]=dict(opt_start=names[ostart],opt_pass=names[opass],population_class_size_start=len(names)-2,population_class_size_pass=2,
                       fitted_rules=picked,fitted_policy_outcomes={"pass":dict(zip(METRICS,map(float,mean[fpass]))),"start":dict(zip(METRICS,map(float,mean[fstart])))},
                       fitted_rule_margin=float(mean[fstart,0]-mean[fpass,0]),empirical_class_margin=float(mean[ostart,0]-mean[opass,0]),
                       elapsed_class_margin=float(mean[2:,1].min()-mean[:2,1].min()),
                       cost_optimal_rules_elapsed_margin=float(mean[ostart,1]-mean[opass,1]),
                       requested_outcomes_fitted={"pass":dict(zip(METRICS,map(float,arr[:,fpass,1].mean(0)))),"start":dict(zip(METRICS,map(float,arr[:,fstart,1].mean(0))))})
    means,half,z=bootdiff(np.concatenate(all_d,axis=1));assert len(means)==260
    lower,upper=means-half,means+half
    signs={"together_raw":1,"together_verdict":-1,"split_raw":-1,"split_verdict":1}
    for name,start,end in info:
        bounds=[project(v,start,end) for v in (lower,upper)]
        assert abs(project(means,start,end)-res[name]["empirical_class_margin"])<1e-8
        sg=signs[name];res[name]["class_margin_simultaneous95"]=bounds;res[name]["predicted_sign"]=sg
        res[name]["sign_certified"]=bool((bounds[0]>0 if sg>0 else bounds[1]<0))
        res[name]["elapsed_sign_agrees"]=bool(sg*res[name]["elapsed_class_margin"]>0)
    order=list(signs);w=np.array([1,-1,-1,1])
    centre=np.array([res[k]["empirical_class_margin"] for k in order])
    limits=np.array([res[k]["class_margin_simultaneous95"] for k in order])
    interaction=[w@centre,w@np.where(w>0,limits[:,0],limits[:,1]),w@np.where(w>0,limits[:,1],limits[:,0])]
    out=dict(test_n=len(ds),fit_n=60,hashes=hashes,p=p,resamples=RESAMPLES,bootstrap_seed=1251930001,paired_contrasts=len(means),max_t_critical=z,
       cells=res,signed_interaction=list(map(float,interaction)),all_four_directions_certified=all(v["sign_certified"] for v in res.values()),
       all_four_elapsed_points_agree=all(v["elapsed_sign_agrees"] for v in res.values()))
    dump(HERE/"results.json",out)
    print({k:[r["empirical_class_margin"],r["class_margin_simultaneous95"]] for k,r in res.items()},flush=True)


if __name__=="__main__":
    {"fit":fit,"test":evaluate}[sys.argv[1]]()
