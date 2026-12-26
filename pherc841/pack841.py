"""Build lossless text-only deployment grids from the fitted D0 correction."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

FORMAT="PHerc0841.full-r2-d0-grids.1"
PRIOR="61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
LIMIT=4_000_000


def _payload(array):
    grid=np.asarray(array)
    if grid.ndim!=3 or grid.dtype!=np.float64 or not np.isfinite(grid).all():
        raise ValueError("Expected three-dimensional finite float64 parameters")
    # One line per contiguous Z run. JSON's shortest round-trip decimal
    # representation is lossless on conversion back to binary64.
    planes=[]
    for plane in grid:
        rows=[json.dumps(row.tolist(),separators=(",",":"),allow_nan=False) for row in plane]
        planes.append("[\n"+",\n".join(rows)+"\n]")
    raw=("[\n"+",\n".join(planes)+"\n]\n").encode("ascii")
    if len(raw)>=LIMIT:
        raise ValueError("Deployment component exceeds the four-megabyte limit")
    return raw


def pack(model,dest):
    """Write a fresh directory. Accept a registered model or its fitted field.

    Only the scalar evaluation settings and the two already realized lattices
    are exported. No training positions, file system paths or prior parameters.
    """
    f=getattr(model,"field",model)
    if (getattr(f,"method","spline")!="spline" or getattr(f,"disabled",False)
            or np.any(getattr(f,"param",0)) or f.coeff.ndim!=4 or f.coeff.shape[-1]!=3):
        raise ValueError("Expected an enabled zero-affine D0 spline")
    if np.any((f.support<0)|(f.support>1)):
        raise ValueError("Support must lie in [0,1]")
    meta=dict(format=FORMAT,prior_record_sha256=PRIOR,axes="XYZ",units="D0 voxels",
              origin=np.asarray(f.origin).tolist(),offset=np.asarray(f.offset).tolist(),
              spacing=float(f.spacing),step=float(f.step),cap=float(f.cap),
              shrink=float(f.shrink),max_gradient=float(f.max_gradient),arrays={})
    payload={}
    for k,g in (("coeff-x",f.coeff[...,0]),("coeff-y",f.coeff[...,1]),
                ("coeff-z",f.coeff[...,2]),("support",f.support)):
        data=_payload(g)
        name=k+".json"
        payload[name]=data
        meta["arrays"][k]=dict(file=name,shape=list(g.shape),bytes=len(data),
                               sha256=sha256(data).hexdigest())
    payload["model.json"]=(json.dumps(meta,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("ascii")
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    for name,data in payload.items():
        with (dest/name).open("xb") as f:
            f.write(data)
    return dest/"model.json"
