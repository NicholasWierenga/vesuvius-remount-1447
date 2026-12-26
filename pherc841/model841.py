"""Load PHerc.841 registration from four plain JSON arrays and an official R2 map.

All coordinates are absolute level-zero voxel centers in XYZ order. No network,
private calibration positions, CT or optimizer are required by this module.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

FORMAT="PHerc0841.full-r2-d0-grids.1"
PRIOR="61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
_BATCH=32768
_KEYS=("coeff-x","coeff-y","coeff-z","support")


def _xyz(x):
    p=np.asarray(x,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
        raise ValueError("Expected finite N by 3 XYZ coordinates")
    return p


def _read(path,limit):
    with path.open("rb") as f:
        data=f.read(limit+1)
    if len(data)>limit:
        raise ValueError("Oversize model component")
    return data.replace(b"\r\n",b"\n")


def _array(root,key,record):
    if record["file"]!=key+".json":
        raise ValueError("Unexpected parameter file name")
    filename=root/(key+".json")
    if filename.is_symlink() or filename.resolve().parent!=root:
        raise ValueError("Parameter file must be an adjacent regular JSON file")
    shape=record["shape"]
    if (len(shape)!=3 or any(type(x) is not int or x<1 or x>4096 for x in shape)
            or math.prod(shape)>1_000_000):
        raise ValueError("Invalid lattice shape")
    raw=_read(filename,3_999_999)
    if len(raw)!=record["bytes"] or sha256(raw).hexdigest()!=record["sha256"]:
        raise ValueError("Checksum or length mismatch for "+key)
    values=np.asarray(json.loads(raw),dtype=object)
    if any(type(v) not in (float,int) for v in values.flat):
        raise ValueError("Expected numeric lattice coefficients")
    grid=np.asarray(values,dtype=np.float64)
    if grid.dtype.kind not in "fiu" or grid.shape!=tuple(shape) or not np.isfinite(grid).all():
        raise ValueError("Invalid grid data for "+key)
    return grid.astype(np.float64,copy=False)


def _sample(grid,points):
    return map_coordinates(grid,points.T,order=3,mode="grid-constant",cval=0.,prefilter=False)


def _triple(values):
    if len(values)!=3 or any(type(v) is not int or abs(v)>10**8 for v in values):
        raise ValueError("Invalid lattice origin")
    return np.asarray(values,dtype=np.int64)


def _scalar(value):
    if type(value) not in (int,float) or not np.isfinite(value) or value<=0.:
        raise ValueError("Expected a positive finite deployment scale")
    return float(value)


class CompactField:
    """Precomputed XYZ displacement coefficients and independent support lattice."""
    def __init__(self,path):
        source=Path(path).resolve()
        meta=json.loads(_read(source,16_384))
        if (meta["format"]!=FORMAT or meta["prior_record_sha256"]!=PRIOR
                or meta["axes"]!="XYZ" or meta["units"]!="D0 voxels"
                or set(meta["arrays"])!=set(_KEYS)):
            raise ValueError("Expected the PHerc.841 D0 residual model")
        self.origin=_triple(meta["origin"])
        self.offset=_triple(meta["offset"])
        self.spacing=_scalar(meta["spacing"])
        self.step=_scalar(meta["step"])
        self.cap=_scalar(meta["cap"])
        self.shrink=_scalar(meta["shrink"])
        self.max_gradient=_scalar(meta["max_gradient"])
        if self.shrink>1. or self.max_gradient>=1.:
            raise ValueError("Invalid correction limits")
        grids=[_array(source.parent,k,meta["arrays"][k]) for k in _KEYS]
        self.coeff=np.stack(grids[:3],axis=-1)
        self.support=grids[3]
        if np.any((self.support<0.) | (self.support>1.)):
            raise ValueError("Invalid support")
        for grid in (self.coeff,self.support,self.origin,self.offset):
            grid.setflags(write=False)

    def predict(self,xyz,return_support=False):
        p=_xyz(xyz)
        out=np.zeros_like(p)
        support=np.zeros(len(p))
        for a in range(0,len(p),_BATCH):
            sl=slice(a,a+_BATCH)
            grid=p[sl]/self.step-self.offset
            inside=((grid>-2)&(grid<np.asarray(self.support.shape)+1)).all(1)
            if not inside.any():
                continue
            support[sl][inside]=np.clip(_sample(self.support,grid[inside]),0.,1.)
            live=support[sl]>0.
            if not live.any():
                continue
            knots=p[sl][live]/self.spacing-self.origin
            delta=np.column_stack([_sample(self.coeff[...,i],knots) for i in range(3)])
            delta *= self.shrink
            # Smooth radial saturation, matching the fitted correction.
            n=np.linalg.norm(delta,axis=1)
            limited=n>.75*self.cap
            if limited.any():
                u=n[limited]/self.cap
                delta[limited] *= ((.75+.25*np.tanh(4*(u-.75)))/u)[:,None]
            out[sl][live]=support[sl][live,None]*delta
        return (out,support) if return_support else out

    def forward(self,xyz):
        p=_xyz(xyz)
        return p+self.predict(p)

    def inverse(self,xyz,*,tolerance=1.e-8,max_steps=80):
        target=_xyz(xyz)
        if not np.isfinite(tolerance) or tolerance<=0 or max_steps<1:
            raise ValueError("Invalid inverse options")
        result=target.copy()
        active=np.arange(len(target))
        for _ in range(max_steps):
            if not len(active):
                return result
            updated=target[active]-self.predict(result[active])
            err=np.linalg.norm(result[active]-updated,axis=1)
            result[active]=updated
            active=active[err>tolerance*(1.-self.max_gradient)]
        if len(active):
            raise RuntimeError("Correction inverse did not converge")
        return result


class Registered:
    """D0 to F0 and back using the published R2 map in the appropriate direction."""
    def __init__(self,prior,field):
        self.prior=prior
        self.field=field

    def forward(self,xyz):
        return self.prior.forward(self.field.forward(xyz))

    def inverse(self,xyz):
        return self.field.inverse(self.prior.inverse(_xyz(xyz)))

    def support(self,xyz):
        return self.field.predict(xyz,return_support=True)[1]



def load_model(path,prior_path=None):
    """Load a grid manifest and the separately verified official R2 map.

    Use an explicit prior_path, an adjacent prior.json, or the conventional
    records/map_transform.json below PHERC841_CACHE.
    """
    if __package__:
        from .official.r2 import load as load_prior
    else:
        from official.r2 import load as load_prior
    index=Path(path).resolve()
    if prior_path is None:
        adjacent=index.with_name("prior.json")
        if adjacent.is_file():
            prior_path=adjacent
        else:
            cache=Path(os.environ.get("PHERC841_CACHE",Path.cwd()/"cache"/"pherc841"))
            prior_path=cache/"records"/"map_transform.json"
    return Registered(load_prior(Path(prior_path)),CompactField(index))
