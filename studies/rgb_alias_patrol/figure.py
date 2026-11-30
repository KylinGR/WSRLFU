"""Prespecified layout zero. Use the paths selected by the calibration-locked sighted policy."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE=Path(__file__).resolve().parent
LABELS=("Ground image","Frontal image","Lateral image","Carton dispatch","Drum dispatch")
ROUTES={"s_wait":"Wait upstairs","s_descend":"Return downstairs","s_pass":"Finish upstairs"}
COLORS=("#185859","#673d2a")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def render(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    pol=json.loads((HERE/"fit.json").read_bytes())["policies"]["sighted"]
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],"font.size":7,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,
                         "xtick.direction":"out","legend.frameon":False})
    fig=plt.figure(figsize=(7.18,3.07),facecolor="white")
    left=.126;gap=.008;w=(.993-left-4*gap)/5
    xs=[left+i*(w+gap) for i in range(5)]
    for a,b,label in ((0,1,"Before lateral motion"),(2,2,"After lateral motion"),(3,4,"Final exposure on the chosen route")):
        fig.text((xs[a]+xs[b]+w)/2,.98,label,ha="center",va="top",size=8.0,weight="semibold")
        fig.add_artist(plt.Line2D([xs[a],xs[b]+w],[.931,.931],transform=fig.transFigure,color="#8e9699",lw=.55))
    for j,label in enumerate(LABELS):
        fig.text(xs[j]+w/2,.917,label,ha="center",va="top",size=7.5)
    originals=out/"originals";originals.mkdir(exist_ok=True)
    sample={};manifest=[]
    for g in (0,1):
        sample[g]={}
        for c in (0,1):
            branch=folder/f"000_{g}_{c}"/"s_pass"
            common=json.loads((branch/"episode.json").read_bytes())
            side=next(z for z in common["receipts"] if z["kind"]=="side")
            from optical import side_visibility
            selected=pol["paths"][str(int(side_visibility(side)))]
            use=folder/f"000_{g}_{c}"/selected
            row=json.loads((use/"episode.json").read_bytes())
            assert row["executor"]==selected
            sample[g][c]=(use,row,{r["kind"]:r for r in row["receipts"]})
    for g in (0,1):
        yc=.865-g*.416
        route=sample[g][0][1]["executor"];assert sample[g][1][1]["executor"]==route
        fig.text(.004,yc-.095,("Wing clear","Wing blocks")[g],ha="left",va="center",size=8.2,weight="bold",color=COLORS[g])
        fig.text(.004,yc-.155,ROUTES[route].replace(" ","\n",1),ha="left",va="top",size=7.1,color="#20272a",linespacing=1.10)
        for j,(kind,c) in enumerate((("initial",0),("front",0),("side",0),("cargo",0),("cargo",1))):
            use,row,rec=sample[g][c]
            r=rec.get(kind)
            ax=fig.add_axes([xs[j],yc-.28,w,.28])
            ax.set_axis_off()
            if r is None or not r["turned"]:
                ax.text(.5,.5,"No exposure",ha="center",va="center")
                manifest.append(dict(g=g,c=c,kind=kind,missing=True))
                continue
            file=use/(kind+".png")
            copy=originals/f"wing_{g}_cargo_{c}_{kind}.png"
            copy.write_bytes(file.read_bytes())
            im=np.array(Image.open(file).convert("RGB"))
            assert im.shape==(192,256,3) and sha(im.tobytes())==r["raw_sha"]
            ax.imshow(im,interpolation="nearest",aspect="equal")
            crop=None
            if j>=2:
                # Both side panels and both upper terminal panels share the unobstructed
                # pre-release berth locator. Closed lower terminal panels use the ground locator.
                anchor_g=0
                ref=sample[anchor_g][0]
                anchor="side" if j==2 or route=="s_wait" else "initial"
                reference=np.asarray(Image.open(ref[0]/(anchor+".png"))).astype(int)
                R,G,B=np.moveaxis(reference,-1,0)
                blue=(B-R>26)&(B-G>13)&(B>55)
                Y,X=np.where(blue)
                if len(X)==0:
                    cx,cy=113,65
                else:
                    cx=int(round(float(np.median(X))));cy=int(round(float(np.median(Y))))
                halfw,halfh=(32,13) if anchor=="side" else (43,17)
                # Show the freight deck just above its blue floor stencil.
                cx=int(np.clip(cx,halfw,256-halfw));cy=int(np.clip(cy-5,halfh,192-halfh))
                x0,x1,y0,y1=cx-halfw,cx+halfw,cy-halfh,cy+halfh
                crop=[x0,y0,x1,y1]
                ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,lw=.5,edgecolor="#f6ce71"))
                zoom=fig.add_axes([xs[j],yc-.400,w,.11]);zoom.axis("off")
                zoom.imshow(im[y0:y1,x0:x1],interpolation="nearest",aspect="equal")
            manifest.append(dict(shutter=g,cargo=c,kind=kind,selected_route=route,path=str(file.relative_to(folder.parent)),
                                 raw_sha=r["raw_sha"],file_sha=sha(file.read_bytes()),original_png=str(copy.relative_to(out)),full_size=[256,192],
                                 raw_crop_xyxy_exclusive=crop,source_pixels=r["source_pixels"],time=r["time"]))
    fig.savefig(out/"alias_pair.pdf",bbox_inches=None,metadata={"Title":"Which image opens a route to a signed receipt?"})
    fig.savefig(out/"alias_pair.png",dpi=330,bbox_inches=None,facecolor="white")
    plt.close(fig)
    (out/"alias_pair_sources.json").write_text(json.dumps(dict(seed=1540300001,layout=0,items=manifest),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,default=HERE/"test_fixed_optics");p.add_argument("--output",type=Path,default=HERE/"figures")
    args=p.parse_args();render(args.input,args.output)
