"""Pull categorical D0 labels onto an F-level image patch with a full XYZ map.

Volume readers need only shape, dtype and basic three-dimensional slicing.
There is no image reader, fit, web client or registration solver in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import operator

import numpy as np


def _vec(values, name, positive=False):
    try:
        a = tuple(operator.index(i) for i in values)
    except TypeError as exc:
        raise ValueError(f"{name} needs three integers") from exc
    if len(a) != 3 or any(abs(x) > 2**40 or (positive and x <= 0) for x in a):
        raise ValueError(f"invalid {name}")
    return np.asarray(a, dtype=np.int64)


@dataclass
class LabelPatch:
    labels: np.ndarray               # untouched integer class IDs in image ZYX order
    valid: np.ndarray                # False is unknown even when labels contains 0
    field_support: np.ndarray | None # optional D0 residual-field taper weight
    source_reads: int
    source_voxels: int

    def has_foreground(self, classes=None):
        hit = self.labels > 0 if classes is None else np.isin(self.labels, tuple(classes))
        return bool((hit & self.valid).any())


def patch_key(original_key, parameter_bytes, image_shape0_zyx, level, min_support=None,
              ignore_value=None):
    """Extend the dataset cache key with all map bytes, support policy and grid."""
    digest = hashlib.sha256()
    for raw in parameter_bytes:
        digest.update(hashlib.sha256(raw).digest())
    settings = ["D0-to-F-categories-v1", str(original_key), digest.hexdigest(),
                _vec(image_shape0_zyx, "image shape", True).tolist(), operator.index(level),
                None if min_support is None else float(min_support),
                None if ignore_value is None else operator.index(ignore_value)]
    return hashlib.sha256(json.dumps(settings, allow_nan=False).encode()).hexdigest()


def source_contract(labels,ignore_value):
    """Refuse incompatible explicit metadata or an impossible missing-class ID."""
    dtype=np.dtype(labels.dtype)
    if dtype.kind not in "bui":
        raise TypeError("Use integer or boolean labels")
    axes=[getattr(getattr(labels,"metadata",None),"dimension_names",None),
          getattr(labels,"attrs",{}).get("_ARRAY_DIMENSIONS")]
    for names in axes:
        if names is not None and tuple(str(n).lower() for n in names)!=("z","y","x"):
            raise ValueError("Categorical arrays must be stored in ZYX order")
    if ignore_value is not None:
        lo,hi=(0,1) if dtype.kind=="b" else (np.iinfo(dtype).min,np.iinfo(dtype).max)
        if not lo<=operator.index(ignore_value)<=hi:
            raise ValueError("Ignore value outside the categorical data type")


def nearest(x):
    """Ties toward increasing index, including the predecessor of 0.5."""
    x=np.asarray(x,dtype=np.float64)
    base=np.floor(x)
    if not np.isfinite(base).all() or (np.abs(base)>2**48).any():
        raise ValueError("Invalid categorical address")
    return base.astype(np.int64)+(x>=base+.5)


def _gather(labels, ids, valid, indices, source_zyx, read_limit, ignore_value):
    """Group exact source indices into bounded reads and scatter to the output."""
    reads = samples = 0
    dtype = ids.dtype
    # A silent fill is not an annotation. Allow sparse fill only when ignored.
    if type(labels).__module__.split(".")[0]=="zarr":
        if ignore_value is None or labels.fill_value!=ignore_value:
            if labels.shards is not None:
                raise ValueError("Sharded labels require an explicitly ignored fill value or a mask-aware reader")
            labels=labels.with_config({"read_missing_chunks":False})

    def gather(ii, src):
        nonlocal reads, samples
        if len(ii) == 0:
            return
        lo, hi = src.min(0), src.max(0) + 1
        extent = hi - lo
        size = math.prod(extent.tolist())
        if size > read_limit:
            # Split by sampled coordinates. A curved map may have an interior
            # extremum outside the box formed by its eight mapped corners.
            order = np.argsort(src[:, extent.argmax()], kind="stable")
            k = len(order) // 2
            for half in (order[:k], order[k:]):
                gather(ii[half], src[half])
            return
        block = np.asanyarray(labels[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))])
        if block.shape != tuple(extent) or block.dtype != dtype:
            raise ValueError("reader returned a short or type-inconsistent block")
        got = block[tuple((src - lo).T)]
        values = np.asarray(got)
        keep = ~np.ma.getmaskarray(got)
        if ignore_value is not None:
            keep &= values != ignore_value
        ids[ii[keep]] = values[keep]
        valid[ii[keep]] = True
        reads += 1
        samples += size

    gather(indices, source_zyx)
    return reads, samples


def pull_labels(labels, model, start_zyx, shape_zyx, *, image_shape0_zyx, level=0,
                ignore_value=None, min_support=None, batch=32768, read_limit=2097152):
    """Gather nearest D0 classes at every valid F image centre.

    model.inverse takes absolute F0 XYZ voxel centres and returns D0 XYZ.
    model.support, if available, receives D0 points and returns weights in [0,1].
    Set min_support explicitly to abstain below that weight. The default retains
    valid prior-only samples too. Ignore values and missing support never become
    valid negatives. Values tie toward increasing index at exact half voxels.
    """
    start = _vec(start_zyx, "start")
    source_contract(labels,ignore_value)
    shape = _vec(shape_zyx, "patch shape", True)
    f0 = _vec(image_shape0_zyx, "image shape", True)
    d0 = _vec(labels.shape, "labels shape", True)
    level, batch, read_limit = map(operator.index, (level, batch, read_limit))
    count = math.prod(shape.tolist())
    if count > 2**24 or not 0 <= level <= 16 or not 1 <= batch <= 2**18:
        raise ValueError("patch, level or batch out of supported range")
    if not 1 <= read_limit <= 2**24:
        raise ValueError("invalid source read limit")
    dtype = np.dtype(labels.dtype)
    if dtype.kind not in "bui":
        raise TypeError("categorical labels must have a boolean or integer dtype")
    has_support = callable(getattr(model, "support", None))
    if min_support is not None and (not has_support or not 0 <= min_support <= 1):
        raise ValueError("support cut requires model.support and a threshold in [0,1]")
    if ignore_value is not None:
        ignore_value = operator.index(ignore_value)
    ids = np.zeros(count, dtype=dtype)
    valid = np.zeros(count, dtype=bool)
    taper = np.full(count, np.nan, dtype=np.float64) if has_support else None
    reads = samples = 0

    for first in range(0, count, batch):
        ii = np.arange(first, min(first + batch, count), dtype=np.int64)
        pos = np.column_stack(np.unravel_index(ii, tuple(shape))) + start
        centres = (pos.astype(np.float64) + 0.5) * (1 << level) - 0.5
        ok = ((centres >= -0.5) & (centres < f0 - 0.5)).all(axis=1)
        ii = ii[ok]
        if not len(ii):
            continue
        mapped = np.asarray(model.inverse(centres[ok, ::-1]), dtype=np.float64)
        if mapped.shape != (len(ii), 3):
            raise ValueError("model.inverse must return N x 3 XYZ")
        ok = ((mapped >= -0.5) & (mapped < d0[::-1] - 0.5)).all(axis=1)
        ii, mapped = ii[ok], mapped[ok]
        if not len(ii):
            continue
        if has_support:
            weight = np.asarray(model.support(mapped), dtype=np.float64)
            if weight.shape != (len(ii),) or not ((weight >= 0) & (weight <= 1)).all():
                raise ValueError("model.support must return N finite weights in [0,1]")
            taper[ii] = weight
            if min_support is not None:
                ok = weight >= min_support
                ii, mapped = ii[ok], mapped[ok]
        source = nearest(mapped[:, ::-1])
        n, m = _gather(labels, ids, valid, ii, source, read_limit, ignore_value)
        reads += n
        samples += m
    return LabelPatch(ids.reshape(shape), valid.reshape(shape),
                      None if taper is None else taper.reshape(shape), reads, samples)


def iter_label_tiles(labels, model, start_zyx, shape_zyx, *, tile_zyx=(64, 64, 64),
                     fast=False, **kwargs):
    """Yield (relative ZYX slices, LabelPatch, optional bound metadata).

    Consumers can stop at the first known foreground, populate an existing
    output array or emit chunks to a caller-owned local store.
    """
    start = _vec(start_zyx, "start")
    shape = _vec(shape_zyx, "shape", True)
    tile = _vec(tile_zyx, "tile size", True)
    if fast:
        from fast_labels import pull_fitted
    n = (shape + tile - 1) // tile
    for index in np.ndindex(tuple(n)):
        lo = np.asarray(index, dtype=np.int64) * tile
        hi = np.minimum(lo + tile, shape)
        args = labels, model, start + lo, hi - lo
        if fast:
            patch, details = pull_fitted(*args, **kwargs)
        else:
            patch, details = pull_labels(*args, **kwargs), None
        dest = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        yield dest, patch, details
