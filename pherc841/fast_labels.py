"""Bounded nearest-class remapping for the fixed PHerc.841 registration.

Use pull_labels for continuous support values. This fast path certifies only
the discrete addresses. It re-evaluates ambiguous positions with model.inverse.
"""
from functools import lru_cache
import math
from operator import index
import numpy as np

from official.grid import _plan, _expand
from nonlinear_labels import LabelPatch, _gather, _vec, nearest, pull_labels, source_contract


def _size(v):
    return float(np.max(np.linalg.norm(v,axis=-1) if v.ndim==4 else np.abs(v)))


def _derivatives(coeff,step):
    """Bound vector first and second derivatives by maximum knot differences."""
    a=np.pad(coeff,[(2,2)]*3+[(0,0)]*(coeff.ndim-3))
    first=[np.diff(a,axis=i) for i in range(3)]
    g=np.linalg.norm([_size(v) for v in first])/step
    h=np.linalg.norm([_size(np.diff(v,axis=j)) for v in first for j in range(3)])/step**2
    return float(g),float(h)


@lru_cache(maxsize=2)
def bounds(model):
    """Valid for the pinned zero-affine field, with its fixed taper."""
    f=model.field
    u=f.coeff
    w=f.support
    if (_size(u)>.75*f.cap or f.shrink!=1. or w.min()<0. or w.max()>1.
            or np.any(getattr(f,"param",0)) or f.spacing!=160. or f.step<=0):
        raise ValueError("Use the direct pull for other correction fields")
    g,h=_derivatives(u,f.spacing)
    b,c=_derivatives(w,f.step)
    first=g+b*_size(u)
    second=h+2*g*b+c*_size(u)
    if not 0<=first<.25 or not 0<=second<1:
        raise ValueError("Correction outside the derivative budget")
    return first,second


def addresses(model,first_xyz,shape,step):
    """Return global D0 XYZ addresses and reproducible work counts. No CT reads."""
    length=np.asarray(shape)[::-1]
    low=np.asarray(first_xyz,float)
    spacing=np.full(3,float(step))
    # Official TPS bound from the radial control-point distances.
    nodes,r2_error=_plan(model.prior._f_to_d,low,length,spacing,.0005)
    size=(length-1)*spacing
    nodes=np.maximum(nodes,np.minimum(length,np.ceil(size/12).astype(int)+1))
    axes=[np.linspace(a,a+s,k) for a,s,k in zip(low,size,nodes)]
    p=np.stack(np.meshgrid(*axes[::-1],indexing="ij"),axis=-1)[...,::-1]
    exact=model.inverse(p.reshape(-1,3)).reshape(p.shape)
    lip,hess=bounds(model)
    variance=sum(_size(np.diff(exact,axis=i))**2 for i in range(3)
                 if shape[i]>1 and shape[i]!=exact.shape[i])/4.
    # Bound the Jensen gap of C(x)=x+v(x) then invert the residual.
    err=float((r2_error+.5*hess*variance+2.e-8)/(1.-lip)+1.e-7)
    out=exact
    for axis,n in enumerate(shape):
        out=_expand(out,axis,int(n))
    risk=(.5-np.abs(out-np.rint(out))<=err).any(-1)
    if np.any(risk):
        out[risk]=model.inverse(low+np.argwhere(risk)[:,::-1]*step)
    stats=dict(nodes=int(np.prod(nodes)),points=int(np.prod(shape)),direct_fallback=int(risk.sum()),
               address_bound_d0=err,prior_bound_d0=r2_error,gradient=lip,hessian=hess)
    return nearest(out),stats


def pull_fitted(labels,model,start_zyx,shape_zyx,*,image_shape0_zyx,level=0,
                ignore_value=None,read_limit=2**21,min_support=None):
    """Nearest labels and validity only. Padded edges and taper cuts use direct queries."""
    start=_vec(start_zyx,"start")
    source_contract(labels,ignore_value)
    shape=_vec(shape_zyx,"shape",True)
    extent=_vec(image_shape0_zyx,"image extent",True)
    d0=_vec(labels.shape,"source",True)
    limit=index(read_limit)
    level=index(level)
    if not 0<=level<=16 or math.prod(shape.tolist())>2**21 or not 1<=limit<=2**24:
        raise ValueError("Invalid level, patch exceeds 128 cubed, or unsupported read limit")
    step=1<<level
    if (min_support is not None or (start<0).any()
            or ((start+shape-.5)*step>=extent).any()):
        result=pull_labels(labels,model,start,shape,image_shape0_zyx=extent,level=level,
                           ignore_value=ignore_value,read_limit=limit,min_support=min_support)
        return result,dict(direct=True,points=result.valid.size)
    dtype=np.dtype(labels.dtype)
    if dtype.kind not in "bui":
        raise TypeError("Use categorical boolean or integer arrays")
    if ignore_value is not None:
        ignore_value=index(ignore_value)
    xyz,stats=addresses(model,(start[::-1]+.5)*step-.5,shape,step)
    address=xyz.reshape(-1,3)[:,::-1]
    sel=np.flatnonzero(((address>=0)&(address<d0)).all(1))
    ids=np.zeros(len(address),dtype=dtype)
    valid=np.zeros(len(address),dtype=bool)
    reads,total=_gather(labels,ids,valid,sel,address[sel],limit,ignore_value)
    return LabelPatch(ids.reshape(shape),valid.reshape(shape),None,reads,total),stats
