"""Dual certificates for a scalar quantization cell intersected with a known residual norm."""
import numpy as np

def upper(v,q,r,lo,hi):
    """Bound rows of v.z given z in its cell, ||z||=1, ||z-q||=r."""
    floor,ceil=(lo-q)/r,(hi-q)/r
    beta=(1-q@q-r*r)/(2*r)
    norm=q@q
    dot=v@q
    orth=np.sqrt(np.maximum(0,np.einsum("ij,ij->i",v,v)-dot*dot/norm))
    eta=np.maximum(1e-9,.5*orth/np.sqrt(max(1e-12,1-beta*beta/norm)))
    lam=(dot-2*eta*beta)/norm
    def state(l,e):
        w=v-l[:,None]*q
        x=np.clip(w/(2*e[:,None]),floor,ceil)
        return x,w
    def bound(l,e):
        x,w=state(l,e)
        result=dot+r*(l*beta+e+np.sum(x*(w-e[:,None]*x),axis=1))
        # Coordinates and normalization use double precision. Allow rounding in
        # the dot with q, the reported residual and the finite dual multipliers.
        slack=4e-11*(1+np.abs(l)+np.abs(e)+np.max(np.abs(w),axis=1))
        return result+slack
    best=bound(lam,eta)
    for _ in range(4):
        left=np.full(len(v),-16.);right=np.full(len(v),16.)
        for __ in range(20):
            mid=.5*(left+right)
            above=(state(mid,eta)[0]@q)>beta
            left=np.where(above,mid,left);right=np.where(above,right,mid)
        lam=.5*(left+right);best=np.minimum(best,bound(lam,eta))
        left=np.full(len(v),1e-10);right=np.full(len(v),8.)
        for __ in range(20):
            mid=.5*(left+right);x,_=state(lam,mid)
            above=np.einsum("ij,ij->i",x,x)>1
            left=np.where(above,mid,left);right=np.where(above,right,mid)
        eta=.5*(left+right);best=np.minimum(best,bound(lam,eta))
    return best

def bounds(v,q,r,levels):
    lo=np.maximum(0,q-.5/levels);hi=np.minimum(1,q+.5/levels)
    floor=v@lo-1e-8;ceil=v@hi+1e-8
    if np.linalg.norm(q)>1e-10 and r>1e-9:
        floor=np.maximum(floor,-upper(-v,q,r,lo,hi))
        ceil=np.minimum(ceil,upper(v,q,r,lo,hi))
    else:
        floor=np.maximum(floor,v@q-r-1e-8);ceil=np.minimum(ceil,v@q+r+1e-8)
    return floor,ceil
