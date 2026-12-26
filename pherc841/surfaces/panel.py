"""Geometry-only D0 survey mesh sampling. No volume reads in this module."""
from pathlib import Path
import hashlib
import json
from collections import Counter
import sys
import os

import numpy as np
from scipy.spatial import cKDTree
from grids.grid841 import SEGMENTS, load_pair
from profiles import profile_check as profile

ROOT = Path(__file__).resolve().parent
SHARED = (ROOT.parent/"assessment").resolve()
sys.path.insert(1, str(ROOT.parent))
sys.path.insert(1, str(SHARED))
import pair841 as pair
SHARED = Path(pair.__file__).resolve().parent

LOCK = {
    "PLAN.md": "2ed6fbd2559d5b43db5978271e38921efa0a0e33f5dcd3752585dd6cad8209df",
    "SUPPORT.md": "db66d898e25d10b99b90af232257e8151d68677f6e6cd6d31adbf5584791e84c",
    "profiles/PLAN.md": "ce439fed0740e557e97ef2a8b62e30b915ba36218874f896fd86a7fbcfde5693",
    "stability/PLAN.md": "aa9c14c20cdb3a8b0a8686a4438921717c80efff3af2308b039c4a0cbfd94a5f",
    "map_holdout.json": "9e2ace2524f76be214dec135537b7231c2698cd4c32a1ca8ee548e7ba92491b6",
}
ROLE = "surface"
RECORDS = Path(os.environ.get("PHERC841_CACHE",Path.cwd()/"cache"/"pherc841"))/"records"
HOLDOUT = RECORDS/"map_holdout.json"
SITE_KEY_SHA = "4100f4eb4db7c8b7d5f64d8042ff807d9258fefe052269b1c255629a1f50e0fc"


def digest(path):
    b=path.read_bytes()
    return hashlib.sha256(b.replace(b"\r\n",b"\n") if path.suffix==".md" else b).hexdigest()


def verify_plan():
    for key, expected in LOCK.items():
        if digest(HOLDOUT if key=="map_holdout.json" else ROOT/key) != expected:
            raise ValueError("Changed input: " + key)
    if digest(SHARED/"PLAN.md") != "c56861f7d5cbd47ee98fb0c4be5c4ede2a27725cec2d2148b3349c64fcea5227":
        raise ValueError("Allocation changed")


def distances(d, f):
    """Max-norm distances to calibration and old evaluation centers, never their answers."""
    meta = json.loads((HOLDOUT).read_bytes())["patches"]
    def nearest(dgrid, fgrid):
        dd = cKDTree(dgrid).query(d, p=np.inf, workers=1)[0]
        df = cKDTree(fgrid).query(f, p=np.inf, workers=1)[0]
        return np.minimum(dd, df)
    cal = nearest(pair.FIT_D, pair.f2(pair.FIT_F))
    hold = nearest([r["centre_zyx"][::-1] for r in meta],
                   pair.f2([r["fine_zyx"][::-1] for r in meta]))
    return cal, np.minimum(cal, hold)


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length>1e-8)


def sortkey(segment, row, col):
    return hashlib.sha256(f"surface-841-v1/{segment}/{row}/{col}".encode("ascii")).hexdigest()


def frame_vectors(grid):
    col = np.roll(grid, -1, 1)-np.roll(grid, 1, 1)
    row = np.roll(grid, -1, 0)-np.roll(grid, 1, 0)
    n = unit(np.cross(col, row))
    u = unit(col)
    return u, np.cross(n, u), n


def contained(xyz, block):
    low, high = profile.support_bounds(xyz)
    orig = np.asarray(block)*64
    return bool((low>=orig).all() and (high<orig+64).all())


def candidates(segment, pool, mesh_cache):
    g = load_pair(segment, mesh_cache)
    d = g.d0.astype(float)
    stencil = g.support.copy()
    for axis in (0, 1):
        for delta in (-1, 1):
            stencil &= np.roll(g.d_valid, delta, axis)
        stencil.swapaxes(axis, 0)[[0,-1]] = False
    u, v, n = frame_vectors(d)
    stencil &= (np.linalg.norm(v,axis=-1) > .99999)
    r,c = np.nonzero(stencil)
    x = d[r,c]
    y = pair.f2(pair.prior(x))
    db = np.floor(x/64).astype(int)
    fb = np.floor(y/64).astype(int)
    ok = np.array([tuple(idx) in pool for idx in db])
    stats = dict(nodes=int(g.valid.sum()), source_holes=int((~g.valid).sum()),
                 f0_excluded=int((g.valid & ~g.f_in_bounds).sum()),
                 further_f2_excluded=int((g.f_in_bounds & ~g.f2_in_bounds).sum()),
                 centers=int(g.support.sum()), stencil=len(r), d_pool=int(ok.sum()))
    for label,frame,blocks in [("d","D",db),("f","F",fb)]:
        ok &= pair.full(frame, blocks) & (pair.block_roles(frame, blocks)==ROLE)
        stats[label+"_role"] = int(ok.sum())
    for label,coord,margin in [("d",x,14),("f",y,16)]:
        local = coord % 64
        ok &= ((local >= margin) & (local <= 63-margin)).all(1)
        stats[label+"_margin"] = int(ok.sum())
    result=[]
    for i in np.flatnonzero(ok):
        rr, cc = int(r[i]), int(c[i])
        frame = [a[rr,cc] for a in [u,v,n]]
        src, target, _ = profile.grids(x[i], *frame, pair.prior)
        if not (contained(src,db[i]) and contained(target,fb[i])):
            continue
        result.append(dict(segment=segment, row=rr, column=cc, d_xyz=x[i].tolist(),
                           u=frame[0].tolist(), v=frame[1].tolist(), n=frame[2].tolist(),
                           D=db[i].tolist(), F=fb[i].tolist(), cube=(db[i]//4).tolist(),
                           rank=sortkey(segment, rr, cc)))
    stats["full_lag"]=len(result)
    return sorted(result,key=lambda z:z["rank"]),stats


def allocate(mesh_cache):
    verify_plan()
    pool = {tuple(q) for q in pair.pool(ROLE)[:,0]}
    groups, summary = {}, {}
    for seg in SEGMENTS:
        rows, summary[seg] = candidates(seg, pool, mesh_cache)
        groups[seg]=iter(rows)
    used_d,used_f=set(),set()
    count=Counter()
    sites=[]
    while True:
        before = len(sites)
        for seg in SEGMENTS:
            if count[seg]>=64:
                continue
            for row in groups[seg]:
                db,fb,cell = map(tuple,[row["D"], row["F"], row["cube"]])
                if count[seg,cell]>=2 or db in used_d or fb in used_f:
                    continue
                sites.append(row)
                used_d.add(db)
                used_f.add(fb)
                count[seg]+=1
                count[seg,cell]+=1
                break
        if len(sites)==before:
            break
    for seg in SEGMENTS:
        summary[seg]["selected"]=count[seg]
    if min(count[seg] for seg in SEGMENTS) == 0:
        raise ValueError("No surface support for at least one segment")
    d=np.array([r["d_xyz"] for r in sites])
    f=pair.f2(pair.prior(d))
    fit,old=distances(d,f)
    _,block=distances(*[64*np.asarray([r[k] for r in sites])+31.5 for k in ("D","F")])
    for i,row in enumerate(sites):
        row.update(id=f"P{i:03}",fit_gap=float(fit[i]),published_gap=float(old[i]),
                   block_gap=float(block[i]))
    return dict(summary=summary,sites=sites,role=ROLE,
                cubes=len({tuple(s["cube"]) for s in sites}), metadata=LOCK)


def sealed_panel(mesh_cache):
    result=allocate(mesh_cache)
    rows=result["sites"]
    key=[[r[k] for k in ("id","segment","row","column","D","F")] for r in rows]
    if hashlib.sha256(json.dumps(key,separators=(",",":")).encode()).hexdigest()!=SITE_KEY_SHA:
        raise ValueError("Surface selection or block allocation changed")
    for frame in ("D","F"):
        ix=np.asarray([r[frame] for r in rows])
        if not (len(set(map(tuple,ix)))==len(rows)==97 and pair.full(frame,ix).all()
                and (pair.block_roles(frame,ix)==ROLE).all()):
            raise ValueError("Role, bounds or block reuse violation")
    return result
