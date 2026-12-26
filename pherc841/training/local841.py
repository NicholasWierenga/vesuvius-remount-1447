"""Subvoxel match on D0 and F2 with positive-corner support and independent masks."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter
from probe841 import main
from official.grid import grid


def blur(a, valid, sigma):
    # Normalized filtering keeps a constant-valued masked object constant at its edge.
    n=gaussian_filter(a,sigma,mode="nearest")
    d=gaussian_filter(valid,sigma,mode="nearest")
    return n / np.maximum(d,.01)


def smooth(a):
    valid=(a>0).astype("f4")
    image=a.astype("f4")
    return valid,image,blur(image,valid,3.4)


def sample(a, xyz):
    return map_coordinates(a,xyz[:,::-1].T,order=1,mode="constant",prefilter=False)


def eligible(bad,xyz):
    # The exterior is missing. Never let zero-valued constant padding certify support.
    ok=np.isfinite(xyz).all(1) & ((xyz>=0.) & (xyz<=np.array(bad.shape[::-1])-1)).all(1)
    ok[ok]=map_coordinates(bad,xyz[ok,::-1].T,order=1,mode="constant",
                           output=np.float64,cval=1.,prefilter=False)==0
    return ok


def unit(array):
    x=array.astype("f8")
    x-=x.mean()
    sd=np.sqrt(x@x/len(x))
    if not np.isfinite(sd) or sd<1.2: raise ValueError("flat")
    return x/sd,sd


def stage(a,b,sigma,pts,loc,jac,shift,safe,*,steps=6):
    sa,ua,ba=a
    sb,ub,bb=b
    da=blur(ua,sa,sigma)-ba
    db=blur(ub,sb,sigma*.975)-bb
    ijk=tuple(pts.T[::-1])
    v=da[ijk].astype("f8")
    grad=np.stack([g[ijk] for g in np.gradient(da)[::-1]],1).astype("f8")
    start=shift.copy()
    for _ in range(steps):
        at=loc+shift
        ok=eligible(safe,at)
        n=ok.sum()
        if n<1300 or n<.62*len(pts):raise ValueError("overlap")
        x,std=unit(v[ok])
        y,_=unit(sample(db,at[ok]))
        g=grad[ok]/std
        g-=g.mean(0)
        g-=np.outer(x,x@g/n)
        h=g.T@g/n
        eig=np.linalg.eigvalsh(h)
        if eig[0]<1e-6 or eig[0]/eig[-1]<.0015:raise ValueError("aperture")
        # Positive contrast and mean-free residual. Regularize very weak directions.
        solver=np.linalg.inv(h+np.eye(3)*np.trace(h)*.0007)
        delta=jac@(solver@(g.T@(x-y)/n))
        step=np.linalg.norm(delta)
        if step<.004:break
        shift=shift+delta*(.85/max(1.,step/.86))
        if np.max(abs(shift))>5.:raise ValueError("radius")
    at=loc+shift
    ok=eligible(safe,at)
    if ok.sum()<1300 or ok.mean()<.62: raise ValueError("support")
    x,std=unit(v[ok])
    y,_=unit(sample(db,at[ok]))
    score=float(x@y/len(x))
    return shift,dict(cc=score,positive=float(ok.mean()),step=float(step),
                      ratio=float(eig[0]/eig[-1]),jump=float(np.linalg.norm(shift-start)))

def align(prior,d,f,raw_d,raw_f):
    # No level-2 corners outside the assigned block. No masked-zero interpolation.
    if any(a.shape!=(64,64,64) or a.dtype!=np.uint8 for a in (raw_d,raw_f)):
        raise ValueError("Expected two native 64-cubes of uint8 CT")
    points=np.indices((28,28,28))[::-1].reshape(3,-1).T
    points=4+2*points
    f0,info=grid(prior,64*d+4.,(28,28,28),step_xyz=2.,tol_d=.002)
    loc=(f0.reshape(-1,3)-1.5)/4-64*f
    src_ok=minimum_filter(raw_d>0,3,mode="constant",cval=0)
    bad=minimum_filter(raw_f>0,3,mode="constant",cval=0)==0
    safe=bad.astype("f4")
    inside=((loc>=4.)&(loc<=59.)).all(axis=1)
    safe_index=inside & src_ok[tuple(points.T[::-1])] & eligible(safe,loc)
    n=int(safe_index.sum())
    ans=dict(accepted=False,reason="support",valid_count=n,bound=info["bound_d"])
    if n<1500 or n<.28*inside.sum():return ans
    pts,loc=points[safe_index],loc[safe_index]
    center=64*d+pts.mean(0)
    jac=prior.jacobian(center[None])[0]/4
    shift=np.zeros(3)
    a=smooth(raw_d)
    b=smooth(raw_f)
    history=[]
    try:
        for sigma in (1.45,.7):
            shift,report=stage(a,b,sigma,pts,loc,jac,shift,safe,steps=7)
            history.append(report)
        change=np.linalg.solve(jac,shift)
        # Exact single-point map correction, independent of the stored reverse fit.
        aim=prior.forward(center[None])[0]+4*shift
        change+=np.linalg.solve(jac,(aim-prior.forward((center+change)[None])[0])/4)
        ans.update(xyz=center.tolist(),score=report["cc"],support=report["positive"],
                   shift_xyz=change.tolist(),steps=history)
        if report["cc"]<.55: raise ValueError("low_cc")
        if report["ratio"]<.004: raise ValueError("anisotropic")
        if report["step"]>.16:raise ValueError("nonconvergent")
        if report["jump"]>.8:raise ValueError("scale")
        if np.linalg.norm(change)>3.5:raise ValueError("large")
        ans.update(accepted=True,reason="ok")
    except ValueError as exc:
        if str(exc) not in ("low_cc","support","flat","anisotropic","nonconvergent","scale","large","aperture","overlap","radius"):
            raise
        ans["reason"]=str(exc)
    return ans


if __name__=="__main__":
    main(align)
