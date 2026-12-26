"""Read D0 categorical labels once per bounded slab for two F-grid transfers.

Place beside model841.py, fast_labels.py, nonlinear_labels.py and official/.
Only local inputs are supported by the CLI. No scans or network are required.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import operator
import os
import tempfile
from pathlib import Path

import numpy as np

from fast_labels import addresses as fitted_addresses
from nonlinear_labels import _gather, _vec, nearest, source_contract
from official.grid import grid

D0_SHAPE = (19400, 7703, 7703)
F0_SHAPE = (15121, 30469, 30469)


@dataclass
class PairedLabels:
    """Arrays are ZYX, and invalid values must be excluded using their masks."""
    official: np.ndarray
    candidate: np.ndarray
    official_valid: np.ndarray
    candidate_valid: np.ndarray
    stats: dict

    @property
    def common(self):
        return self.official_valid & self.candidate_valid

    @property
    def changed(self):
        return self.common & (self.official != self.candidate)


def _official_addresses(prior, xyz0, shape, step):
    mapped, report = grid(prior, xyz0, shape, inverse=True, step_xyz=step, tol_d=0.001)
    error = report["native_output_bound"] + 1.e-7
    risk = (0.5 - np.abs(mapped - np.rint(mapped)) <= error).any(-1)
    if risk.any():
        mapped[risk] = prior.inverse(xyz0 + np.argwhere(risk)[:, ::-1] * step)
    return nearest(mapped), int(risk.sum())


def pull_pair(labels, model, start_zyx, shape_zyx, *, source_origin_zyx=None, level=0,
              ignore_value=None, direct=False, read_limit=2**21):
    """Return R2 and fitted categorical patches with independent validity masks.

    labels is the whole D0 lattice or a D0 subarray with source_origin_zyx set.
    start_zyx is in the requested F level. Pass direct=True for unapproximated
    point evaluations. This API does not threshold the geometric taper.
    """
    start = _vec(start_zyx, "F-level start")
    shape = _vec(shape_zyx, "patch shape", True)
    src_shape = _vec(labels.shape, "survey-label shape", True)
    source_contract(labels,ignore_value)
    dtype = np.dtype(labels.dtype)
    if dtype.kind not in "biu":
        raise TypeError("Categorical arrays must have integer or Boolean values")
    if source_origin_zyx is None:
        if tuple(src_shape) != D0_SHAPE:
            raise ValueError("Supply an explicit D0 source_origin_zyx for a crop")
        source_origin_zyx = (0,0,0)
    origin = _vec(source_origin_zyx, "D0 crop origin")
    if np.any(origin<0) or np.any(origin + src_shape > D0_SHAPE):
        raise ValueError("Survey crop outside PHerc.841 D0")
    level, read_limit = operator.index(level), operator.index(read_limit)
    if level not in (0,2) or not 1 <= read_limit <= 2**24:
        raise ValueError("Use F0 or F2 and a positive bounded source slab")
    if ignore_value is not None:
        ignore_value = operator.index(ignore_value)
    count = math.prod(shape.tolist())
    if count > 64**3:
        raise ValueError("Use iter_pairs for patches larger than 64 cubed")
    step = 1 << level
    first = (start[::-1] + .5) * step - .5
    padded = (start<0).any() or ((start + shape - .5)*step >= F0_SHAPE).any()
    stats = dict(level=level, mode="direct" if direct or padded else "bounded",
                 cells=count, image_start_zyx=start.tolist(), shape_zyx=shape.tolist(),
                 source_origin_zyx=origin.tolist(), source_shape_zyx=src_shape.tolist(),
                 ignore_value=ignore_value,read_limit=read_limit)
    if direct or padded:
        positions = np.indices(shape, dtype=np.int64).reshape(3,-1).T + start
        input_xyz = (positions[:, ::-1]+.5)*step - .5
        ok = ((input_xyz >= -.5) & (input_xyz < np.asarray(F0_SHAPE[::-1])-.5)).all(1)
        out_idx = np.flatnonzero(ok)
        if len(out_idx):
            xyz = input_xyz[ok]
            pair = np.stack([nearest(fn(xyz)) for fn in (model.prior.inverse, model.inverse)], axis=0)
            if pair.shape!=(2,len(xyz),3):
                raise ValueError("Expected both maps to return N by 3 XYZ coordinates")
        else:
            pair = np.empty((2,0,3), dtype=np.int64)
    else:
        o, o_fallback = _official_addresses(model.prior, first, shape, step)
        c, meta = fitted_addresses(model, first, shape, step)
        stats.update(official_fallback=o_fallback, candidate_fallback=meta["direct_fallback"])
        pair = np.stack((o.reshape(-1,3), c.reshape(-1,3)), axis=0)
        out_idx = np.arange(count)
    # One combined address list means a single read for ordinary small patches.
    # Compute each validity mask separately, including partial survey crops.
    local = pair.reshape(-1,3)[:, ::-1] - origin
    present = ((local>=0) & (local<src_shape)).all(1)
    dest = np.concatenate((out_idx, count+out_idx))[present]
    ids = np.zeros(2*count,dtype=dtype)
    valid = np.zeros(2*count,dtype=bool)
    reads, voxels = _gather(labels, ids, valid, dest, local[present], read_limit, ignore_value)
    ids = ids.reshape((2,*shape))
    valid = valid.reshape((2,*shape))
    stats.update(source_reads=reads, source_voxels=voxels, official_valid=int(valid[0].sum()),
                 candidate_valid=int(valid[1].sum()))
    result = PairedLabels(ids[0],ids[1],valid[0],valid[1],stats)
    stats.update(common=int(result.common.sum()), changed_on_common=int(result.changed.sum()))
    return result


def iter_pairs(labels, model, start_zyx, shape_zyx, *, tile_zyx=(64,64,64), **settings):
    """Yield output-relative ZYX slices and their PairedLabels without building a volume."""
    start = _vec(start_zyx, "F-level start")
    shape = _vec(shape_zyx, "output shape", True)
    tile = _vec(tile_zyx, "tile shape", True)
    if math.prod(tile.tolist()) > 64**3:
        raise ValueError("Tile exceeds 64 cubed")
    for i in np.ndindex(tuple((shape+tile-1)//tile)):
        lo = np.asarray(i)*tile
        hi = np.minimum(lo+tile, shape)
        region = tuple(slice(int(x),int(y)) for x,y in zip(lo,hi))
        yield region, pull_pair(labels,model,start+lo,hi-lo,**settings)


def main(argv=None):
    from model841 import load_model
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=Path("model.json"))
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True,help="Local D0 integer NPY or Zarr array")
    p.add_argument("--source-origin-zyx",type=int,nargs=3,help="Absolute D0 origin of a crop")
    p.add_argument("--start-zyx",type=int,nargs=3,required=True,help="First F-level image index")
    p.add_argument("--shape-zyx",type=int,nargs=3,default=(64,64,64))
    p.add_argument("--level",type=int,choices=(0,2),default=0)
    p.add_argument("--ignore-value",type=int)
    p.add_argument("--source-id",help="Optional local annotation revision ID for the output record")
    p.add_argument("--read-limit",type=int,default=2**21,help="Maximum source voxels in one logical slice")
    p.add_argument("--direct",action="store_true")
    p.add_argument("--out",type=Path,required=True,help="New local .npz output")
    a = p.parse_args(argv)
    if a.out.suffix.lower()!=".npz" or a.out.exists() or a.out.is_symlink():
        p.error("Choose a new .npz path")
    if a.labels.is_dir():
        import zarr
        if a.out.resolve().is_relative_to(a.labels.resolve()):
            p.error("Keep the output outside the label store")
        labels = zarr.open_array(str(a.labels.resolve()),mode="r")
    elif a.labels.is_file() and a.labels.suffix.lower()==".npy":
        labels = np.load(a.labels,mmap_mode="r",allow_pickle=False)
    else:
        p.error("Expected a local integer NPY file or Zarr array directory")
    try:
        model = load_model(a.model,a.prior)
        r = pull_pair(labels,model,a.start_zyx,a.shape_zyx,source_origin_zyx=a.source_origin_zyx,
                      level=a.level,ignore_value=a.ignore_value,direct=a.direct,read_limit=a.read_limit)
    finally:
        # The gather creates independent integer outputs. Release the CLI's
        # own mapping immediately even when a Windows caller reuses this process.
        if isinstance(labels,np.memmap) and labels._mmap is not None:
            labels._mmap.close()
    r.stats.update(coarse="20250821151531",fine="20260319124803",
                   source_id=a.source_id,source_format="zarr" if a.labels.is_dir() else "npy",
                   source_fill=int(labels.fill_value) if getattr(labels,"fill_value",None) is not None else None,
                   axes="ZYX",source_dtype=str(labels.dtype),
                   missing_chunks="reject unless fill equals the explicit ignore value",
                   model_manifest_sha256=sha256(a.model.read_bytes()).hexdigest(),
                   prior_file_sha256=sha256(a.prior.read_bytes()).hexdigest())
    encoded = json.dumps(r.stats,sort_keys=True,allow_nan=False)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage=Path(tmp)/"pair.npz"
        np.savez_compressed(stage,official=r.official,candidate=r.candidate,
                            official_valid=r.official_valid,candidate_valid=r.candidate_valid,
                            changed=r.changed,metadata=encoded)
        if os.name=="nt":
            stage.rename(a.out)
        else:
            os.link(stage,a.out)
    print(encoded)


if __name__=="__main__":
    main()
