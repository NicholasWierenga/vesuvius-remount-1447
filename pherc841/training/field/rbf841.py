"""Anisotropic thin-plate control adapted from the ScrollPhase cross-acquisition fit.

Only training correspondences and optional match confidence are inputs. The
nominal estimator is affine least squares plus degree-one regularized RBF,
sampled as a cubic lattice. The common D0 support gate and cap are applied last.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates, spline_filter

from .field841 import Field, _points, _support_lattice, _median, _affine, _huber

FORMAT = "pherc841.anisotropic-tps.v1"
SHAPE = (7703,7703,19400)  # D0 dimensions in XYZ axis order
STEP = np.array([192.,192.,112.])
DIMS = tuple(map(int,np.ceil((np.asarray(SHAPE)-1)/STEP)+5))
COEFF_SHAPE = (3,*DIMS)


def _lattice(interpolate):
    # Same origin, two extra sites at each end, and mirror end conditions
    # as the cross-acquisition comparator. The output axes are channel/X/Y/Z.
    result=np.empty(COEFF_SHAPE,dtype="<f4")
    yz=np.indices(DIMS[1:]).reshape(2,-1).T
    for i in range(DIMS[0]):
        x=np.empty((len(yz),3))
        x[:,0]=i
        x[:,1:]=yz
        result[:,i]=interpolate((x-2)*STEP).T.reshape(3,*DIMS[1:])
    for row in result:
        spline_filter(row,order=3,output=row,mode="mirror")
    return result


def _reslice(coeff,x):
    coord=(x/STEP+2).T
    return np.column_stack([map_coordinates(v,coord,order=3,mode="mirror",prefilter=False,
                                           output=np.float64) for v in coeff])


def _gradient_bound(coeff):
    # Mirror extension repeats the adjacent differences (up to sign).
    b=[]
    for i,h in enumerate(STEP):
        deriv=np.diff(coeff.astype(np.float64),axis=i+1)
        b.append(float(np.sqrt(np.max(np.sum(deriv**2,axis=0)))/h))
    return float(np.linalg.norm(b))


def _validate(o):
    scalars=[o[k] for k in ("radius","zscale","smoothing","max_shift","max_gradient")]
    if o["robust_huber"] is not None:
        scalars.append(o["robust_huber"])
    if not all(np.isfinite(s) and s>0 for s in scalars) or not o["max_gradient"]<1:
        raise ValueError("Invalid RBF or support scale")
    if type(o["min_neighbors"]) is not int or o["min_neighbors"]<1:
        raise ValueError("Expected a positive integer min_neighbors")


class RBFField(Field):
    """D0 correction using the same compact support and inverse API as Field."""
    def __init__(self,spec):
        if spec.get("format")!=FORMAT:
            raise ValueError("Unknown thin-plate field")
        self.options=dict(spec["options"])
        _validate(self.options)
        self.method="rbf"
        self.training=dict(spec["training"])
        self.radius=float(self.options["radius"])
        self.max_gradient=float(self.options["max_gradient"])
        self.sites=_points(spec["sites"] if len(spec["sites"]) else np.empty((0,3)))
        self.kernel=None
        self.param=np.asarray(spec["affine"],dtype=float)
        if self.param.shape!=(4,3) or not np.isfinite(self.param).all():
            raise ValueError("Bad affine coefficients")
        self.center=self.sites.mean(0) if len(self.sites) else np.zeros(3)
        k=self.options["min_neighbors"]
        self.disabled=spec["lattice"] is None
        self.coeff=None
        variation=0.
        support_bound=0.
        if not self.disabled:
            if len(self.sites)<max(4,k) or len(np.unique(self.sites,axis=0))!=len(self.sites):
                raise ValueError("Invalid support count")
            buf=base64.b64decode(spec["lattice"],validate=True)
            self.coeff=np.frombuffer(buf,dtype="<f4").reshape(COEFF_SHAPE)
            if not np.isfinite(self.coeff).all():
                raise ValueError("Invalid lattice")
            self.support,self.offset,self.step,support_bound=_support_lattice(
                np.ascontiguousarray(self.sites,dtype="<f8").tobytes(),self.radius,k)
            self.disabled=not bool(self.support.any())
            variation=float(np.linalg.norm(self.param[:3],2))+_gradient_bound(self.coeff)
        cap=float(self.options["max_shift"])
        if support_bound>0:
            cap=min(cap,.70*self.max_gradient/support_bound)
        self.cap=cap
        self.shrink=min(1.,(self.max_gradient-cap*support_bound)/variation) if variation>0 else 1.
        self.diagnostics=dict(self.training,method=self.method,unique_support_sites=len(self.sites),
                              disabled=self.disabled,effective_cap=cap,variation_scale=self.shrink,
                              lipschitz_bound=0. if self.disabled else float(
                                  cap*support_bound+self.shrink*variation))

    def _base(self,x):
        base=self.center@self.param[:3]+self.param[3]
        local=(x-self.center)@self.param[:3]+_reslice(self.coeff,x)
        return base+self.shrink*local

    def to_dict(self):
        packed=None if self.coeff is None else base64.b64encode(self.coeff.tobytes()).decode("ascii")
        return dict(format=FORMAT,options=dict(self.options),training=dict(self.training),
                    affine=self.param.tolist(),sites=self.sites.tolist(),lattice=packed)


def fit(xyz,residual,weights=None,accepted=None,*,cc=None,zscale=2.,smoothing=.15,
        radius=1024.,min_neighbors=3,max_shift=8.,max_gradient=.25,robust_huber=None):
    """Fit on admitted rows only. Prefer cc=NCC for the published smoothing rule.

    When cc is supplied, weights control inclusion only. Otherwise confidence is
    approximated by inverse mean-normalized reliability. robust_huber is an
    optional outlier sensitivity arm and is disabled in the published analogue.
    """
    o=dict(zscale=float(zscale),smoothing=float(smoothing),radius=float(radius),
           min_neighbors=min_neighbors,max_shift=float(max_shift),max_gradient=float(max_gradient),
           robust_huber=None if robust_huber is None else float(robust_huber))
    _validate(o)
    x=_points(xyz,finite=False)
    d=_points(residual,finite=False)
    n=len(x)
    w=np.ones(n) if weights is None else np.asarray(weights,dtype=float)
    a=np.ones(n,dtype=bool) if accepted is None else np.asarray(accepted)
    if d.shape!=x.shape or w.shape!=(n,) or a.shape!=(n,) or a.dtype!=np.bool_:
        raise ValueError("Invalid residual, weights or Boolean acceptance mask")
    if not np.isfinite(w[a]).all() or (w[a]<0).any():
        raise ValueError("Invalid weight")
    a=a & (w>0)
    x,d,w=x[a],d[a],w[a]
    if not np.isfinite(x).all() or not np.isfinite(d).all() or len(x)>4096:
        raise ValueError("Need at most 4096 finite training matches for dense RBF")
    if cc is not None:
        confidence=np.asarray(cc,dtype=float)
        if confidence.shape!=(n,):
            raise ValueError("NCC count mismatch")
        confidence=confidence[a]
        if not np.isfinite(confidence).all() or (confidence<=0).any() or (confidence>1.000001).any():
            raise ValueError("Expected positive NCC in (0,1] for admitted rows")
        noise=np.clip((.9/confidence)**4,.8,4.)
    else:
        noise=np.clip(w.mean()/w,.8,4.) if len(w) else w
    sites=np.unique(x,axis=0)
    meta=dict(input_rows=n,accepted_rows=len(x),excluded_rows=n-len(x),
              confidence_source="ncc" if cc is not None else "inverse_weight")
    spec=dict(format=FORMAT,options=o,training=meta,sites=sites,affine=np.zeros((4,3)),lattice=None)
    if len(sites)<max(4,min_neighbors) or np.linalg.matrix_rank(x-x.mean(0))<3:
        meta["fallback"]="insufficient 3D geometry"
        return RBFField(spec)
    mean=x.mean(0)
    design=np.column_stack((x,np.ones(len(x))))
    affine=np.linalg.lstsq(design,d,rcond=None)[0]
    diff=d-design@affine
    scaling=np.array([1.,1.,zscale])/1000.
    if robust_huber is not None:
        robust=_affine(x,d,1/noise,mean,1000.,_median(d,1/noise),robust_huber,6)
        deviation=d-robust[0]-(x-mean)@robust[1:]/1000.
        noise=noise/_huber(deviation,robust_huber)**2
    tps=RBFInterpolator((x-mean)*scaling,diff,kernel="thin_plate_spline",
                        smoothing=smoothing*noise,degree=1)
    def local(q):
        return tps((q-mean)*scaling)
    coeff=_lattice(local)
    errors=np.linalg.norm(local(x)-_reslice(coeff,x),axis=1)
    meta["lattice_fit_error_median_p95_max"]=np.quantile(errors,[.5,.95,1.]).tolist()
    spec.update(affine=affine,lattice=base64.b64encode(coeff.tobytes()).decode("ascii"))
    return RBFField(spec)


def load(path_or_dict):
    data=path_or_dict if isinstance(path_or_dict,dict) else json.loads(
        Path(path_or_dict).read_text(encoding="utf8"))
    return RBFField(data)
