"""Fixed-block signed feature codec and outward intervals for native float32 products."""
import zlib
import numpy as np

BLOCKS=8
DIM=384
STEP=DIM//BLOCKS
U32=2.0**-24
DOT_GAMMA=DIM*U32/(1-DIM*U32)


def wire(data):
    packed=zlib.compress(data,6)
    return b'z'+packed if len(packed)<len(data) else b'r'+data


def pack_codes(q,b):
    shifts=np.arange(b-1,-1,-1)
    return np.packbits(((q.ravel()[:,None]>>shifts)&1).ravel()).tobytes()


def unpack_codes(payload,b):
    bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8)).reshape(DIM,b)
    return (bits*(1<<np.arange(b-1,-1,-1))).sum(axis=1).reshape(BLOCKS,STEP)


def encode(v,b):
    assert v.shape==(DIM,) and v.dtype==np.float32 and np.isfinite(v).all()
    v=v.astype(np.float64).reshape(BLOCKS,STEP)
    lo=v.min(axis=1);hi=v.max(axis=1);size=(hi-lo)/((1<<b)-1)
    q=np.rint((v-lo[:,None])/np.where(size==0,1,size)[:,None]).astype('u1')
    baseline=lo[:,None]+q*size[:,None]
    n=np.linalg.norm(v,axis=1);r=np.linalg.norm(v-baseline,axis=1)
    codes=pack_codes(q,b)
    assert np.array_equal(unpack_codes(codes,b),q)
    endpoints=np.stack((lo,hi),axis=1).astype('<f4').tobytes()
    lengths=np.stack((n,r),axis=1).astype('<f8').tobytes()
    return (codes+endpoints+lengths,codes+endpoints)


def parse(payload,b):
    n=DIM*b//8
    q=unpack_codes(payload[:n],b)
    bounds=np.frombuffer(payload[n:n+BLOCKS*8],dtype='<f4').astype(float).reshape(BLOCKS,2)
    step=(bounds[:,1]-bounds[:,0])/((1<<b)-1)
    coarse=bounds[:,:1]+q*step[:,None]
    if len(payload)==n+BLOCKS*8:return coarse,None,None,None,None
    lengths=np.frombuffer(payload[n+BLOCKS*8:],dtype='<f8').reshape(BLOCKS,2)
    lo=np.maximum(bounds[:,:1],coarse-step[:,None]/2)
    hi=np.minimum(bounds[:,1:],coarse+step[:,None]/2)
    return coarse,lo,hi,lengths[:,0],lengths[:,1]


def support(x,headers,b,naive=False):
    """Return distance lower/upper bounds and center estimates for all current/history pairs."""
    x=np.asarray(x,dtype=float)
    decoded=[parse(row,b) for row in headers]
    center=np.stack([d[0] for d in decoded])
    estimate=x@center.reshape((len(center),DIM)).T
    dist=lambda dot:np.sqrt(np.maximum(0,1-np.clip(dot,-1,1)))
    if naive:return dist(estimate)
    low=np.zeros_like(estimate);high=np.zeros_like(estimate)
    norm=np.stack([d[3] for d in decoded]);radius=np.stack([d[4] for d in decoded])
    for j in range(BLOCKS):
        sl=slice(j*STEP,(j+1)*STEP)
        X=x[:,sl];bar=center[:,j]
        lower=np.stack([d[1][j] for d in decoded]);upper=np.stack([d[2][j] for d in decoded])
        xp=np.maximum(X,0);xn=np.minimum(X,0)
        box_lo=xp@lower.T+xn@upper.T;box_hi=xp@upper.T+xn@lower.T
        c=np.linalg.norm(bar,axis=1);N=norm[:,j];R=radius[:,j]
        dot=X@bar.T;nx=np.linalg.norm(X,axis=1)[:,None]
        # Dot against signed displacements and the true codeword-sphere intersection.
        direction=np.divide(bar,c[:,None],out=np.zeros_like(bar),where=c[:,None]>0)
        axis=X@direction.T
        proj=np.divide(N*N+c*c-R*R,2*c,out=np.zeros_like(c),where=c>0)
        err=2e-13
        # Near zero the projection formula is ill-conditioned. Enclose its numerator's rounding
        # and widen the perpendicular component by the same projection uncertainty.
        stable=c>np.maximum(1e-10,1e-6*N)
        proj_error=512*np.finfo(np.float64).eps*(1+N*N+c*c+R*R)/np.maximum(2*c,1e-10)
        min_proj=np.maximum(0,np.abs(proj)-proj_error)
        width=np.sqrt(np.maximum(0,nx*nx-axis*axis)+err)*np.sqrt(np.maximum(0,N*N-min_proj*min_proj)+err)
        width+=nx*proj_error
        spherical_lo=np.where(stable,axis*proj-width,-nx*N)
        spherical_hi=np.where(stable,axis*proj+width,nx*N)
        low+=np.maximum.reduce((box_lo,dot-nx*R,spherical_lo))-err
        high+=np.minimum.reduce((box_hi,dot+nx*R,spherical_hi))+err
    slack=DOT_GAMMA*np.linalg.norm(x,axis=1)[:,None]*np.linalg.norm(norm,axis=1)[None,:]+3e-11
    assert np.all(low<=high+slack)
    return np.maximum(0,dist(high+slack)-3e-7),dist(low-slack)+3e-7,dist(estimate)
