"""RGB receipt symbols. A single berth marker remains visible from an oblique balcony."""
import numpy as np
from scipy.ndimage import label, find_objects
from apparatus import rgb_features, decode as frontal_decode, preview as frontal_preview

def features(image):
    f=rgb_features(image)
    if f[2]!=1:
        return f
    r,g,b=np.moveaxis(image.astype(np.int32),-1,0)
    mask=(r-g>35)&(b-g>25)&(r>60)&(b>45)
    h,w=mask.shape
    mask[:int(.15*h)]=False
    mask[int(.93*h):]=False
    regions=label(mask)[0]
    marker=next(s for j,s in enumerate(find_objects(regions),1) if s and (regions[s]==j).sum()>=2)
    y,x=marker
    # The side camera sees the right-hand side of the remaining fixed bollard.
    crop=np.s_[max(0,y.start-10):min(h,y.stop+12), max(0,x.start-3):min(w,x.stop+18)]
    r,g,b=r[crop],g[crop],b[crop]
    return [int(((r-g>24)&(g-b>13)&(r>59)).sum()),
            int(((g-r>25)&(g-b>17)&(g>49)).sum()),1,0,
            int(((b-r>26)&(b-g>12)&(b>50)).sum())]

def decode(f):
    if f is None:return -1
    if f[2]!=1:return frontal_decode(f)
    return int(f[1]>f[0]) if max(f[:2])>=12 and abs(f[1]-f[0])>=8 else -1

def preview(f):
    return f[4]>=15 if f[2]==1 else bool(frontal_preview(f))
