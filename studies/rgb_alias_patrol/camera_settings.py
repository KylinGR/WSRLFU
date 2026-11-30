"""Inspect the original and shared optical map settings at the first registered development seed."""
from pathlib import Path
import json
from native import AliasScene,spec,mj

def settings():
    sim=AliasScene()
    result=[]
    for design in ("original","balcony","fixed_optics"):
        for g in (0,1):
            sim.initialize(spec("dev",0,g,0,design))
            model=sim.model
            extent=float(model.stat.extent)
            fractions={k:float(getattr(model.vis.map,k)) for k in ("znear","zfar","fogstart","fogend")}
            result.append(dict(design=design,shutter=g,extent=extent,center=model.stat.center.tolist(),
                               fovy_deg=[float(model.camera(c).fovy.item()) for c in ("nearcam","farcam")],
                               map_metres={k:v*extent for k,v in fractions.items()},
                               flags={k:bool(sim.render.scene.flags[getattr(mj.mjtRndFlag,"mjRND_"+k)]) for k in ("FOG","SHADOW","REFLECTION")}))
    sim.render.close()
    return result

if __name__=="__main__":
    print(json.dumps(settings(),sort_keys=True,indent=2))
