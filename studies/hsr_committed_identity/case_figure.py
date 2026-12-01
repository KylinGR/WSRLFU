"""Show three dated HSR point-cloud crops and the two actual replay branches."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"hsr_visual_witness"))
from geometry import load_pcd


def render(native, traces, out):
    z=json.loads(gzip.decompress(traces.read_bytes()))
    base=z["runs"]["0.8|scope|BigRoom|4"]
    other=next(e["episode"] for e in z["interventions"] if (e["room"],e["old"],e["name"],e["lag"])==("BigRoom",4,"055_baseball",1))
    fig=plt.figure(figsize=(8.5,3.15))
    grid=fig.add_gridspec(2,3,height_ratios=[1.25,1.05],left=.045,right=.985,top=.87,bottom=.03,wspace=.17,hspace=.12)
    titles=["Visit 5  ·  same current report","Visit 6  ·  next purchase","Visit 7  ·  later report"]
    notes=["Unconfirmed candidate on surface 1","Pudding box on surface 1","Baseball on surface 4"]
    labels=[("Write","Store surface 1 and its appearance.","Retain the older search cue."),("Next search","Buy surface 1 first. Sign wrong object.","Buy surface 11 first. Leave report open."),("Next report","No location confirmed.","Confirm baseball in a peer’s scan.")]
    for col, (ep,idx) in enumerate(((base,0),(base,1),(other,2))):
        ax=fig.add_subplot(grid[0,col])
        day=ep["dates"][idx]; visit=day["visit"]; row=day["rows"]["055_baseball"]
        pick=row["pick"]; plane=pick["plane"]
        raw=next((native/"current_geometry"/"BigRoom"/f"scene{visit}"/"planes"/str(plane)).glob("*.pcd"))
        xyz,rgb=load_pcd(raw.read_bytes())
        with np.load(native/"candidates"/"BigRoom"/f"scene{visit}.npz") as cand:
            g=np.flatnonzero(cand["plane"]==plane)[pick["local"]]
            selected=cand["ix"][cand["offsets"][g]:cand["offsets"][g+1]]
        center=np.r_[pick["xy"],np.median(xyz[selected,2])]
        crop=np.flatnonzero(np.all(np.abs(xyz[:,:2]-center[:2])<.14,axis=1)&(np.abs(xyz[:,2]-center[2])<.14))
        order=crop[np.argsort(xyz[crop,2])]
        ax.scatter(*(xyz[order,:2]-center[:2]).T,s=.4,c=rgb[order]/255,rasterized=True,linewidths=0)
        lo,hi=np.quantile(xyz[selected,:2]-center[:2],[.01,.99],axis=0)
        ax.add_patch(plt.Rectangle(lo,*(hi-lo),fill=False,color="#b54e17" if col<2 else "#14705f",lw=1.25))
        ax.set_aspect("equal");ax.set_xlim(-.14,.14);ax.set_ylim(-.14,.14);ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_edgecolor("#bbc5c7")
        ax.plot([-.127,-.077],[-.124,-.124],color="black",lw=1.4);ax.text(-.126,-.115,"5 cm",fontsize=6)
        ax.set_title(titles[col],fontweight="bold",fontsize=10,pad=8)
        ax=fig.add_subplot(grid[1,col]);ax.axis("off")
        ax.text(0,.95,notes[col],fontsize=9,color="#31343a",va="top",fontweight="bold")
        _,save,skip=labels[col]
        for y,tag,s,color in ((.59,"Save",save,"#ab481d"),(.21,"Skip",skip,"#116a5b")):
            ax.text(0,y,tag,fontsize=8.4,fontweight="bold",color=color)
            ax.text(0,y-.16,s,fontsize=8.25)
    fig.savefig(out,bbox_inches="tight",pad_inches=.06,dpi=210)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("visual","trace","out"):p.add_argument(n,type=Path)
    a=p.parse_args();render(a.visual,a.trace,a.out)
