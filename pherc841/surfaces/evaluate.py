"""Matched, no-fit surface comparison. The caller supplies an already locked model."""
import json
from pathlib import Path

import numpy as np

from panel import pair, digest, ROOT, contained
from profiles import profile_check as prof
from profiles.positive import all_positive
from stability import check, texture
import controls841

OFFSETS = np.stack(np.meshgrid(np.arange(-4,5), np.arange(-8,9), np.arange(-8,9),
                               indexing="ij"), axis=-1)
CONTROLS = ["official", "atlas", "official_affine", "yuichi_affine", "hagh_affine"]


def arrays(s):
    n, v, u = [np.asarray(s[k]) for k in ("n", "v", "u")]
    d = np.asarray(s["d_xyz"])
    patch = d + OFFSETS @ np.stack((n,v,u))
    rays = prof.d_grid(d,u,v,n)
    return patch, rays


def sample(a, xyz, block):
    if a is None or not contained(xyz,block):
        return np.full(xyz.shape[:-1], np.nan), False
    origin=np.array(block)*64
    return prof.sample(a,xyz,origin), bool(all_positive(a,xyz,origin))


def _split(y):
    return y[:2601].reshape(9,17,17,3),y[2601:].reshape(33,9,3)


def measure_site(s, model=None):
    dp,dr=arrays(s)
    d,f=s["d_block"],s["f_block"]
    db,fb=s["D"],s["F"]
    tx,d_tex=sample(d,dp,db)
    rd,d_ray=sample(d,dr,db)
    points=np.concatenate([dp.reshape(-1,3),dr.reshape(-1,3)])
    mapped=controls841.predictions(points,model)
    _,official=_split(mapped["official"])
    targets,normal=prof.f_grid(official)
    lag_bundle,f_lag=sample(f,targets,fb)
    lag=prof.score(rd,lag_bundle)
    methods={}
    for name,y in mapped.items():
        mapped_tex,mapped_rays=_split(y)
        ft,f_tex=sample(f,pair.f2(mapped_tex),fb)
        fr,f_ray=sample(f,pair.f2(mapped_rays),fb)
        shifted_tex,f_naive=sample(f,mapped_tex/4,fb)
        shifted_rays,fr_naive=sample(f,mapped_rays/4,fb)
        shift,tangent=check.project(official,mapped_rays,normal)
        offset=float(shift[16,4])
        residual=None if lag["lag_f2"] is None else abs(offset-lag["lag_f2"])
        if name=="official":
            if not np.allclose(fr,lag_bundle[24],rtol=0,atol=1e-10,equal_nan=True):
                raise RuntimeError("Lag grid center mismatch")
        crest=check.score(rd,lag_bundle,shift,tangent) if np.isfinite(fr).all() else dict(status="unavailable")
        methods[name]=dict(
            texture=texture.measure(tx,ft), rays=prof.center_score(rd,fr),
            positive_texture=d_tex and f_tex, positive_rays=d_ray and f_ray,
            shifted_texture=texture.measure(tx,shifted_tex), shifted_rays=prof.center_score(rd,shifted_rays),
            shifted_tex_positive=d_tex and f_naive, shifted_ray_positive=d_ray and fr_naive,
            change_normal=offset, change_transverse=float(tangent[16,4]),
            residual_f2=residual, crest=crest)
    return dict(id=s["id"],segment=s["segment"],cube=s["cube"],d_xyz=s["d_xyz"],
                fit_gap=s["fit_gap"], published_gap=s["published_gap"], block_gap=s["block_gap"],
                positive_lag=d_ray and f_lag, d_texture_positive=d_tex, d_rays_positive=d_ray,
                lag=lag, methods=methods)


def _default(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


