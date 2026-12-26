"""Local FFT reference, in D0 and F2 coordinates.

Numerical functions from the PHerc. 1447 study. Only the orientation and
scale are supplied. Coordinates are XYZ and array axes are ZYX.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy import fft, ndimage as ndi


MASK = (slice(2,-2),)*3
N = 60
LIMITS = (52,41,41)  # integer shift in common ZYX, measured in F2 voxels
AXES = tuple(np.arange(-a,a+1,dtype=np.int32) for a in LIMITS)
SHAPE = tuple(map(len,AXES))
MIN_OVERLAP = 8000


def oriented(source, linear):
    """Resample at fixed target pitch, with the two block centers coincident."""
    inv=np.linalg.inv(np.asarray(linear,float))[::-1,::-1]
    return ndi.affine_transform(np.asarray(source,dtype=np.float32),inv,offset=31.5-inv @ np.full(3,31.5),
                                order=3,output_shape=(64,)*3,mode="reflect")


def bandpass(a):
    a=np.asarray(a,dtype=np.float32)
    f=ndi.gaussian_filter(a,.75) - ndi.gaussian_filter(a,2.15)
    # Keep isolated bright voxels / mask seams from dominating the correlation.
    return np.ascontiguousarray(np.clip(f,-48.,48.)[MASK],dtype=np.float32)


@lru_cache(maxsize=1)
def lag_geometry():
    lags=np.ix_(*AXES)
    vox=(N-np.abs(lags[0]))*(N-np.abs(lags[1]))*(N-np.abs(lags[2]))
    return lags,vox


def rectangular_sums(a, direction):
    """Sum each valid-overlap cuboid at every lag. No circular wraparound."""
    out=np.asarray(a,dtype=np.float64)
    for axis,axis_lag in enumerate(AXES):
        lag=direction*axis_lag
        shape=list(out.shape)
        shape[axis]+=1
        sums=np.empty(shape,dtype=np.float64)
        sums.swapaxes(0,axis)[0]=0
        np.cumsum(out,axis=axis,out=sums.swapaxes(0,axis)[1:].swapaxes(0,axis))
        out=np.take(sums,N+np.minimum(0,lag),axis=axis) - np.take(sums,np.maximum(0,lag),axis=axis)
    return out


def fft_ncc(a,b):
    """Full linear high-pass NCC. The positive lag d means compare A(i) with B(i+d)."""
    lags,n=lag_geometry()
    pad=(2*N,)*3
    fa=fft.rfftn(a,s=pad,workers=1)
    fb=fft.rfftn(b,s=pad,workers=1)
    corr=fft.irfftn(fb*np.conj(fa),s=pad,workers=1)[lags]
    del fa,fb
    sa=rectangular_sums(a,-1)
    sb=rectangular_sums(b,1)
    cov=corr-sa*sb/n
    ea=rectangular_sums(a*a,-1)-sa*sa/n
    eb=rectangular_sums(b*b,1)-sb*sb/n
    ok=(n>=MIN_OVERLAP)&(ea>=4*n)&(eb>=4*n)
    norm=np.sqrt(np.maximum(ea*eb,1.))
    return np.where(ok,cov/norm,-np.inf)


def slices(d,margin=0):
    si=np.maximum(0,-d)+margin
    sj=N-np.maximum(0,d)-margin
    return tuple(slice(i,j) for i,j in zip(si,sj)),tuple(slice(i,j) for i,j in zip(si+d,sj+d))


def normalize(x):
    z=x.astype(np.float64)-x.mean(dtype=np.float64)
    return z/max(1.e-6,float(z.std()))


def refine(a,b,d):
    """Symmetric linearized refinement on a fixed interior. Step in F2 voxels."""
    s,t=slices(d,1)
    x,y=a[s],b[t]
    stride=max(1,int(np.ceil((x.size/18000.)**(1/3))))
    grid=np.mgrid[tuple(slice(0,m,stride) for m in x.shape)].reshape(3,-1)
    left=grid+np.array([i.start for i in s])[:,None]
    right=left+d[:,None]
    # Symmetric constant Jacobian. 3x3 work only, never solve a dense transform.
    grad=[]
    for q,idx in [(a,left),(b,right)]:
        mu=q[tuple(idx)].std()
        grad.append(np.stack([v[tuple(idx)] for v in np.gradient(q)],axis=-1)/max(float(mu),1.e-6))
    g=np.mean(grad,axis=0,dtype=np.float64)
    g-=g.mean(axis=0)
    info=g.T@g/len(g)
    vals=np.linalg.eigvalsh(info)
    groups=(grid*2>=np.asarray(x.shape)[:,None]).T@[1,2,4]
    shift=np.zeros(3)
    for i in range(6):
        u=ndi.map_coordinates(a,left-shift[:,None]/2,order=1,mode="nearest")
        v=ndi.map_coordinates(b,right+shift[:,None]/2,order=1,mode="nearest")
        u=normalize(u)
        v=normalize(v)
        resid=u-v
        w=np.minimum(1,1.25/np.maximum(abs(resid),1e-8))
        h=g.T*w
        step=np.linalg.solve(h@g+len(g)*np.eye(3)*1.e-5,h@resid)
        if i==5:
            break
        shift+=.9*np.clip(step,-.6,.6)
        shift=np.clip(shift,-1.5,1.5)
    dev=[]
    for k in range(8):
        keep=groups==k
        gg=g[keep]
        mm=gg.T* w[keep]
        if len(gg)>=40:
            r=np.linalg.solve(mm@gg+len(gg)*np.eye(3)*.003,mm@resid[keep])
            dev.append(float(np.linalg.norm(r)))
    return shift,dict(refined_ncc=float(u@v/len(u)),min_gradient_eigenvalue=float(vals[0]),
            eigen_ratio=float(vals[0]/max(vals[-1],1.e-12)),iteration_residual=float(np.linalg.norm(step)),
            octant_q75=float(np.quantile(dev,.75)) if dev else 999.,n_interior=len(u))


def measure(source,target,source_origin_xyz,target_origin_xyz,linear):
    """Return a local correspondence. Inspect status before using the vector."""
    if any(np.shape(a)!=(64,64,64) for a in (source,target)):
        raise ValueError("Expected two ZYX 64^3 blocks")
    if not np.any(source) or not np.any(target):
        return {"status":"empty_block"}
    a=bandpass(oriented(source,linear))
    b=bandpass(target)
    scores=fft_ncc(a,b)
    if not np.isfinite(scores).any():
        return {"status":"insufficient_texture"}
    idx=np.unravel_index(np.argmax(scores),SHAPE)
    d=np.array(idx)-np.array(LIMITS)
    best=float(scores[idx])
    lags,vol=lag_geometry()
    elsewhere=sum((x-y)**2 for x,y in zip(lags,d))>=4**2
    second=float(np.max(scores[elsewhere],initial=-1.))
    gap=best-second
    u,stats=refine(a,b,d)
    displacement=(d+u)[::-1]
    source_mid=np.asarray(source_origin_xyz)+31.5-np.linalg.solve(linear,displacement)*.5
    target_mid=np.asarray(target_origin_xyz)+31.5+displacement*.5
    row=dict(source_xyz=source_mid.tolist(),target_xyz=target_mid.tolist(),lag_xyz=displacement.tolist(),
             peak=best,second=second,gap=gap,overlap=int(vol[idx]),**stats)
    flags=[]
    if (np.abs(d)>=np.array(LIMITS)).any() or vol[idx]<9000:
        flags.append("boundary_peak")
    if best<.30 or stats["refined_ncc"]<.38:
        flags.append("weak_peak")
    if gap<.055:
        flags.append("ambiguous")
    if stats["eigen_ratio"]<.006:
        flags.append("aperture")
    if np.max(np.abs(u))>1.20 or stats["iteration_residual"]>.12:
        flags.append("unstable")
    if stats["octant_q75"]>.75:
        flags.append("local_disagreement")
    row.update(status=flags[0] if flags else "ok",flags=flags)
    return row
