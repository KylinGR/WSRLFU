"""Deterministic RGB-only lens/electronics stress; no semantic masks or class labels."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageFilter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'window_belief_search'))
sys.path.insert(0,str(HERE.parent/'transfer_window'))
from optics import features,decode

PROFILES={
 'clean':(1.,0.,(1.,1.,1.),0.),
 'dim':(.65,.6,(.72,.72,.72),0.),
 'bandwidth':(.26,1.1,(1.,1.,1.),0.),
 'amber':(.75,.35,(1.60,.93,.54),.08),
 'green':(.75,.35,(.77,1.48,.82),.08),
 'veil':(.5,1.6,(.92,1.05,.93),.48),
}
def sensor(frame,profile):
    factor,blur,gains,veil=profile
    img=Image.fromarray(frame)
    if blur:img=img.filter(ImageFilter.GaussianBlur(blur))
    if factor<1:
        size=(round(img.width*factor),round(img.height*factor))
        img=img.resize(size,Image.Resampling.BOX).resize(img.size,Image.Resampling.BILINEAR)
    a=np.asarray(img).astype(float)
    a*=np.asarray(gains)
    if veil:
        h,w=a.shape[:2];y,x=np.mgrid[:h,:w]
        alpha=veil*np.exp(-.5*(((x-w*.53)/(w*.24))**2+((y-h*.55)/(h*.19))**2))
        a=a*(1-alpha[:,:,None])+np.array([225,221,205])*alpha[:,:,None]
    return np.uint8(np.clip(np.round(a),0,255))
def outcome(frame,profile):
    return int(decode(features(sensor(frame,profile))))
