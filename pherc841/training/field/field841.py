"""Smooth, compactly supported corrections in D0 XYZ voxel-center coordinates.

The supplied points are training matches only. The prior transform is external.
Forward is x+r(x) and inverse solves x+r(x)=y using the SAME fitted field.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


METHODS = ("none", "translation", "affine", "kernel", "spline")
VERSION = "pherc841.d0-correction.v1"
_MAX_GRID = 1_500_000
_MAX_SPLINE = 150_000
_CHUNK = 32768
_STENCIL = np.array(list(product(range(4), repeat=3)), dtype=np.int64)


def _points(a, name="xyz", *, finite=True):
    x = np.asarray(a, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or (finite and not np.isfinite(x).all()):
        raise ValueError(f"Expected an N by 3 array of finite {name} values")
    return x


def _median(y, weights):
    order = np.argsort(y, axis=0, kind="stable")
    cumulative = weights[order].cumsum(axis=0)
    i = (cumulative >= cumulative[-1] / 2).argmax(axis=0)
    return y[order[i, np.arange(3)], np.arange(3)]


def _huber(error, delta):
    return delta / np.maximum(delta, np.linalg.norm(error, axis=1))


def _affine(x, y, w, center, spacing, median, huber, iterations):
    design = np.column_stack((np.ones(len(x)), (x-center)/spacing))
    param = np.vstack((median, np.zeros((3, 3))))
    # A small slope penalty also defines the fit on coplanar point sets.
    penalty = np.diag([0., 1.e-3, 1.e-3, 1.e-3])
    for _ in range(iterations):
        wt = w * _huber(y-design@param, huber)
        lhs = design.T * wt
        param = np.linalg.solve(lhs@design + penalty, lhs@y)
    return param


def _axis_bound(c):
    """Derivative bound for a cubic cardinal spline, including the zero exterior."""
    squared = 0.
    for axis in range(3):
        v = np.moveaxis(c, axis, 0)
        # Full neighbor differences include both exposed faces.
        d = np.diff(v, axis=0, prepend=0., append=0.)
        if c.ndim == 4:
            largest = np.max(np.sum(d*d, axis=-1))
        else:
            largest = np.max(np.abs(d))**2
        squared += largest
    return float(np.sqrt(squared))


def _interp(grid, points):
    # The lattice already contains spline coefficients. No image prefilter.
    return map_coordinates(grid, points.T, order=3, mode="grid-constant", cval=0.,
                           prefilter=False)


@lru_cache(maxsize=2)
def _support_lattice(point_bytes, radius, k):
    pts = np.frombuffer(point_bytes, dtype="<f8").reshape(-1, 3)
    for cells in (12, 10, 8, 6):
        step = radius/cells
        reach = radius-2*np.sqrt(3.)*step
        lo = np.floor((pts.min(0)-reach)/step).astype(np.int64)
        hi = np.ceil((pts.max(0)+reach)/step).astype(np.int64)
        shape = hi-lo+1
        size = int(shape[0])*int(shape[1])*int(shape[2])
        if 0 < size <= _MAX_GRID:
            break
    else:
        raise ValueError("Support lattice too large. Increase radius or split the physical domain.")
    # The cubic basis extends two knot widths on each axis. Any nonzero
    # contribution is therefore within radius of k distinct training positions.
    flat = np.empty(size, dtype=np.float64)
    tree = cKDTree(pts)
    for a in range(0, size, _CHUNK):
        b = min(size, a+_CHUNK)
        index = np.column_stack(np.unravel_index(np.arange(a,b), shape))
        d = tree.query((lo+index)*step, k=[k], workers=1)[0][:,0]
        t = np.clip((reach-d)/(.4*reach), 0., 1.)
        flat[a:b] = t*t*(3.-2.*t)
    volume = flat.reshape(tuple(shape))
    volume.setflags(write=False)
    return volume, lo, step, _axis_bound(volume)/step


def _design(x, spacing):
    coord = x/spacing
    ix = np.floor(coord).astype(np.int64)
    u = coord-ix
    lo = ix.min(0)-1
    shape = tuple(map(int, ix.max(0)+3-lo))
    size = int(shape[0])*int(shape[1])*int(shape[2])
    if size > _MAX_SPLINE:
        raise ValueError("Spline lattice too large. Increase spacing.")
    basis = np.stack(((1-u)**3, 4-6*u*u+3*u**3, 1+3*u+3*u*u-3*u**3, u**3),axis=2)/6.
    cols = np.zeros((len(x),64),dtype=np.int32)
    vals = np.ones((len(x),64),dtype=np.float64)
    for j in range(3):
        cols *= shape[j]
        cols += ((ix[:,j]-1-lo[j])[:,None]+_STENCIL[:,j]).astype(np.int32)
        vals *= basis[:,j,_STENCIL[:,j]]
    ptr = np.arange(0,64*(len(x)+1),64,dtype=np.int64)
    mat = sparse.csr_matrix((vals.ravel(),cols.ravel(),ptr),shape=(len(x),size))
    return mat, lo, shape


def _penalty(shape):
    # Local residual weights shrink toward the affine component. Neighbor and
    # second differences control roughness without penalizing the affine trend.
    reg = sparse.eye(int(np.prod(shape)),format="csr")*.025
    for axis,n in enumerate(shape):
        d1 = sparse.diags((-np.ones(n-1),np.ones(n-1)),(0,1),shape=(n-1,n))
        d2 = sparse.diags((np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)),(0,1,2),shape=(n-2,n))
        j = d2.T@d2 + .2*(d1.T@d1)
        before = sparse.eye(int(np.prod(shape[:axis])))
        after = sparse.eye(int(np.prod(shape[axis+1:])))
        reg += sparse.kron(sparse.kron(before,j,format="csr"),after,format="csr")
    return reg.tocsr()


def _spline(x, y, w, spacing, regularization, huber, iterations):
    B,lo,shape = _design(x,spacing)
    penalty = _penalty(shape)*regularization
    Bsq = B.multiply(B)
    coeff = np.zeros((B.shape[1],3))
    for _ in range(iterations):
        wt = w*_huber(y-B@coeff,huber)
        right = B.T@(wt[:,None]*y)
        diagonal = penalty.diagonal()+Bsq.T@wt
        def operator(v):
            return B.T@(wt*(B@v))+penalty@v
        H = LinearOperator(penalty.shape,matvec=operator,dtype=np.float64)
        P = LinearOperator(penalty.shape,matvec=lambda v:v/diagonal,dtype=np.float64)
        old = coeff.copy()
        for axis in range(3):
            result,info = cg(H,right[:,axis],x0=old[:,axis],M=P,
                             rtol=2.e-7,atol=1.e-10,maxiter=1200)
            if info:
                raise RuntimeError(f"Spline solver did not converge ({info})")
            coeff[:,axis] = result
        if np.max(np.abs(coeff-old))<1.e-5:
            break
    return coeff.reshape(*shape,3),lo


def _limit(values, cap):
    """C2 radial saturation. Unchanged below 75% of cap, nonexpansive everywhere."""
    n = np.linalg.norm(values, axis=1)
    where = n>.75*cap
    if where.any():
        u = n[where]/cap
        v = (.75+.25*np.tanh(4*(u-.75)))/u
        values[where] *= v[:,None]
    return values

class Field:
    """Serializable pre-prior residual in D0 XYZ voxel units."""
    def __init__(self, spec):
        if spec.get("format")!=VERSION:
            raise ValueError("Unknown correction format")
        self.method = spec["method"]
        self.options = dict(spec["options"])
        _options(self.method, **self.options)
        self.spacing = float(self.options["spacing"])
        self.max_gradient = float(self.options["max_gradient"])
        self.radius = float(self.options["radius"])
        self.training = dict(spec["training"])
        self.sites = _points(spec["sites"] if len(spec["sites"]) else np.empty((0,3)))
        if len(self.sites)>100000 or len(np.unique(self.sites,axis=0))!=len(self.sites):
            raise ValueError("Invalid support sites")
        self.center = np.asarray(spec["center"],dtype=float)
        self.param = np.asarray(spec["affine"],dtype=float)
        if self.param.shape!=(4,3) or self.center.shape!=(3,):
            raise ValueError("Invalid affine parameters")
        if not np.isfinite(self.param).all() or not np.isfinite(self.center).all():
            raise ValueError("Nonfinite parameters")
        self.coeff,self.origin,self.kernel = None,None,None
        k = self.options["min_neighbors"]
        self.disabled = self.method=="none" or len(self.sites)<k
        variation = float(np.linalg.norm(self.param[1:],2))/self.spacing
        support_bound = 0.
        if not self.disabled:
            self.support,self.offset,self.step,support_bound = _support_lattice(
                np.ascontiguousarray(self.sites,dtype="<f8").tobytes(),self.radius,k)
            self.disabled = not bool(self.support.any())
            if self.method=="spline":
                self.origin = np.asarray(spec["origin"],dtype=np.int64)
                self.coeff = np.asarray(spec["coeff"],dtype=np.float64)
                if (self.coeff.ndim!=4 or self.coeff.shape[-1]!=3 or self.origin.shape!=(3,)
                        or self.coeff.size>3*_MAX_SPLINE or not np.isfinite(self.coeff).all()):
                    raise ValueError("Invalid local grid")
                variation += _axis_bound(self.coeff)/self.spacing
            if self.method=="kernel":
                self.kernel=np.asarray(spec["kernel"],dtype=np.float64)
                if (self.kernel.ndim!=2 or self.kernel.shape[1]!=7 or not len(self.kernel)
                        or not np.isfinite(self.kernel).all() or (self.kernel[:,6]<=0).any()):
                    raise ValueError("Invalid kernel coefficients")
                # Derivative = covariance(y,x) / bandwidth^2. Bound directional
                # covariance by one fourth the product of the two diameters.
                xdiam = np.linalg.norm(np.ptp(self.kernel[:,:3],axis=0))
                ydiam = np.linalg.norm(np.ptp(self.kernel[:,3:6],axis=0))
                variation = float(xdiam*ydiam/(4*self.spacing**2))
        cap = float(self.options["max_shift"])
        if support_bound>0.:
            cap = min(cap,.70*self.max_gradient/support_bound)
        self.cap = cap
        budget = self.max_gradient-cap*support_bound
        self.shrink = min(1.,budget/variation) if variation>0 else 1.
        self.diagnostics = dict(self.training,method=self.method,unique_support_sites=len(self.sites),
                                disabled=self.disabled,effective_cap=self.cap,
                                variation_scale=self.shrink,
                                lipschitz_bound=0. if self.disabled else float(
                                    cap*support_bound+self.shrink*variation))

    def to_dict(self):
        data=dict(format=VERSION,method=self.method,options=dict(self.options),
                  training=dict(self.training),sites=self.sites.tolist(),
                  center=self.center.tolist(),affine=self.param.tolist())
        if self.coeff is not None:
            data.update(coeff=self.coeff.tolist(),origin=self.origin.tolist())
        if self.kernel is not None:
            data["kernel"]=self.kernel.tolist()
        return data

    def save(self,path):
        text=json.dumps(self.to_dict(),sort_keys=True,separators=(",",":"),allow_nan=False)
        with Path(path).open("x",encoding="utf8",newline="\n") as f:
            f.write(text+"\n")

    def _base(self,x):
        if self.kernel is not None:
            points=self.kernel[:,:3]
            logits=cdist(x,points,metric="sqeuclidean")
            logits *= -.5/self.spacing**2
            logits += np.log(self.kernel[:,6])
            logits -= logits.max(1)[:,None]
            np.exp(logits,out=logits)
            avg=(logits@self.kernel[:,3:6])/logits.sum(1)[:,None]
            return self.param[0]+self.shrink*(avg-self.param[0])
        variable=((x-self.center)/self.spacing)@self.param[1:]
        if self.coeff is not None:
            indices=x/self.spacing-self.origin
            for j in range(3):
                variable[:,j] += _interp(self.coeff[...,j],indices)
        return self.param[0]+self.shrink*variable

    def predict(self,xyz,return_support=False):
        x=_points(xyz)
        result=np.zeros_like(x,dtype=np.float64)
        weight=np.zeros(len(x))
        if not self.disabled:
            chunk=_CHUNK if self.kernel is None else min(_CHUNK,2_000_000//len(self.kernel))
            for start in range(0,len(x),chunk):
                s=slice(start,start+chunk)
                ix=x[s]/self.step-self.offset
                inside=((ix>-2)&(ix<np.asarray(self.support.shape)+1)).all(1)
                if not inside.any():
                    continue
                weight[s][inside]=np.clip(_interp(self.support,ix[inside]),0.,1.)
                use=weight[s]>0
                if use.any():
                    result[s][use]=weight[s][use,None]*_limit(self._base(x[s][use]),self.cap)
        return (result,weight) if return_support else result

    def forward(self,xyz):
        x=_points(xyz)
        return x+self.predict(x)

    def inverse(self,xyz,*,tolerance=1.e-8,max_steps=80):
        target=_points(xyz)
        if not np.isfinite(tolerance) or tolerance<=0 or max_steps<1:
            raise ValueError("Invalid inverse options")
        x=target.copy()
        if self.disabled or not len(x):
            return x
        active=np.arange(len(x))
        for _ in range(max_steps):
            nxt=target[active]-self.predict(x[active])
            update=np.linalg.norm(x[active]-nxt,axis=1)
            x[active]=nxt
            active=active[update>tolerance*(1-self.max_gradient)]
            if not len(active):
                return x
        raise RuntimeError("Inverse failed to converge at requested tolerance")


def _options(method,spacing,regularization,radius,min_neighbors,max_shift,max_gradient,huber,iterations):
    if method not in METHODS:
        raise ValueError(f"Method must be one of {METHODS}")
    for n in (spacing,regularization,radius,max_shift,max_gradient,huber):
        if not np.isfinite(n) or n<=0:
            raise ValueError("Scale and solver options must be positive and finite")
    if not 0<max_gradient<1:
        raise ValueError("max_gradient must be below one for contraction")
    if type(min_neighbors) is not int or min_neighbors<1 or type(iterations) is not int or iterations<1:
        raise ValueError("Neighbor count and iterations must be positive integers")


def fit(xyz, residual, weights=None, accepted=None, *, method="spline", spacing=512.,
        regularization=.2, radius=None, min_neighbors=3, max_shift=8.,
        max_gradient=.25, huber=.5, iterations=6):
    """Use the same reliability weights and abstentions for every tested rule.

    xyz and residual are N by 3 arrays of D0 coordinates and shifts. Nonfinite
    values are permitted only on rejected rows. Positive reliability weights are
    normalized to mean one. No test positions are used to define the lattice.
    """
    opts=dict(spacing=float(spacing),regularization=float(regularization),
              radius=float(2*spacing if radius is None else radius),min_neighbors=min_neighbors,
              max_shift=float(max_shift),max_gradient=float(max_gradient),huber=float(huber),
              iterations=iterations)
    _options(method,**opts)
    x=_points(xyz,finite=False)
    y=_points(residual,"residual",finite=False)
    n=len(x)
    w=np.ones(n) if weights is None else np.asarray(weights,dtype=float)
    mask=np.ones(n,dtype=bool) if accepted is None else np.asarray(accepted)
    if len(y)!=n or w.shape!=(n,) or mask.shape!=(n,) or mask.dtype!=np.bool_:
        raise ValueError("Mismatched matches, weights, or Boolean acceptance")
    if not np.isfinite(w[mask]).all() or (w[mask]<0).any():
        raise ValueError("Invalid reliability weights")
    keep=mask & (w>0)
    x,y,w=x[keep],y[keep],w[keep]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite accepted coordinates or residuals")
    if len(x)>100000 or (len(x) and np.abs(x).max()>1.e8):
        raise ValueError("Training geometry exceeds practical model limits")
    unique=np.unique(x,axis=0)
    spec=dict(format=VERSION,method=method,options=opts,sites=unique,
              training=dict(input_rows=n,accepted_rows=int(len(x)),excluded_rows=int(n-len(x))),
              center=np.zeros(3),affine=np.zeros((4,3)))
    if method=="none" or len(unique)<min_neighbors:
        return Field(spec)
    w=w/w.mean()
    center=np.average(x,axis=0,weights=w)
    median=_median(y,w)
    spec.update(center=center)
    spec["affine"][0]=median
    if method=="translation":
        return Field(spec)
    param=_affine(x,y,w,center,spacing,median,huber,iterations)
    trend=param[0]+((x-center)/spacing)@param[1:]
    if method=="kernel":
        # Huber reliability from the common robust affine trend. Clip gross
        # local outliers to limit the leverage of an isolated bad correspondence.
        delta=y-trend
        robust=w*_huber(delta,huber)
        adjusted=trend+delta*_huber(delta,3*huber)[:,None]
        spec["kernel"]=np.column_stack((x,_limit(adjusted,max_shift),robust))
    else:
        spec["affine"]=param
        if method=="spline":
            coeff,origin=_spline(x,y-trend,w,spacing,regularization,huber,iterations)
            spec.update(origin=origin,coeff=coeff)
    return Field(spec)


def load(path_or_dict):
    """Load an explicit dictionary or a path saved by Field.save."""
    data=path_or_dict if isinstance(path_or_dict,dict) else json.loads(
        Path(path_or_dict).read_text(encoding="utf8"))
    return Field(data)
