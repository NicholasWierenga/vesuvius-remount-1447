"""Positive-definite D0 residual estimator with a compact deployment taper."""
from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from scipy.ndimage import spline_filter
from field.field841 import Field, _points
from field.field841 import fit as fit_field


def covariance(r,kind):
    if kind=="matern":
        h=np.sqrt(3.)*r
        return (1.+h)*np.exp(-h)
    if kind=="wendland":
        u=r/3.5
        return (1.+4*u)*np.maximum(0.,1.-u)**4
    if kind=="gauss":
        return np.exp(-.5*r*r)
    if kind=="exp":
        return np.exp(-r)
    raise ValueError("Unrecognized covariance")


def krige(x,delta,cc,*,length=320.,zscale=1.,nugget=.12,kind="matern",robust=0,power=4):
    """Weighted kernel ridge posterior mean with an optional LOO outlier pass."""
    if (not np.isfinite([length,nugget,zscale,power]).all() or min(length,nugget,zscale)<=0
            or not 0<=power<=16 or type(robust) is not int or not 0<=robust<=4):
        raise ValueError("Invalid kernel")
    x=_points(x)
    delta=_points(delta)
    cc=np.asarray(cc,float)
    if not len(x) or cc.shape!=(len(x),) or len(delta)!=len(x) or not np.all((cc>0)&(cc<=1.00001)):
        raise ValueError("Need aligned positive NCC")
    factors=np.array([1.,1.,zscale])/length
    anchors=x*factors
    if not np.isfinite(anchors).all():raise ValueError("Invalid scaled anchors")
    k=covariance(cdist(anchors,anchors),kind)
    noise=nugget*np.clip((.9/cc)**power,.25,8.)
    if not np.isfinite(k).all() or not np.isfinite(noise).all() or (noise<=0).any():
        raise ValueError("Ill-conditioned kernel")
    I=np.diag_indices(len(x))
    for step in range(robust+1):
        K=k.copy()
        K[I]+=noise
        chol=cho_factor(K,lower=True,check_finite=False)
        weights=cho_solve(chol,delta,check_finite=False)
        if step<robust:
            loo=weights/np.diag(cho_solve(chol,np.eye(len(x)),check_finite=False))[:,None]
            err=np.linalg.norm(loo,axis=1)
            noise*=np.maximum(1.,err/(np.median(err)*2.5+1.e-6))**2

    def evaluate(points):
        pts=_points(points)
        result=np.empty_like(pts)
        size=max(1,2_500_000//len(x))
        for j in range(0,len(pts),size):
            sl=slice(j,j+size)
            result[sl]=covariance(cdist(pts[sl]*factors,anchors),kind)@weights
        return result
    return evaluate


def discretize(x,delta,cc,*,step=160.,radius=1280.,cap=3.,**opts):
    """Deploy the D0 posterior mean as a compact smooth uniform B-spline field.

    Predict at fixed knots and prefilter once. The field carries the independently
    checked support taper, derivative budget and contraction inverse.
    """
    x=_points(x)
    if not np.isfinite([step,radius,cap]).all() or min(step,radius,cap)<=0:
        raise ValueError("Invalid deployment spacing or support")
    eval_at=krige(x,delta,cc,**opts)
    base=fit_field(x,delta,method="translation",spacing=step,radius=radius,
                   min_neighbors=3,max_shift=cap,max_gradient=.25)
    spec=base.to_dict()
    spec["method"]="spline"
    spec["affine"]=np.zeros((4,3)).tolist()
    lo=np.floor((x.min(0)-radius)/step).astype(int)-3
    hi=np.ceil((x.max(0)+radius)/step).astype(int)+4
    shape=tuple((hi-lo).tolist())
    if np.prod(shape)>150000:raise ValueError("Oversized posterior lattice")
    grid=np.indices(shape).reshape(3,-1).T
    samples=eval_at((grid+lo)*step).reshape(*shape,3)
    coefficients=np.stack([spline_filter(samples[...,i],order=3) for i in range(3)],-1)
    spec["origin"]=lo.tolist()
    spec["coeff"]=coefficients
    spec["training"].update(estimator="kernel ridge",params=opts)
    return Field(spec)
