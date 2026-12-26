"""Evaluate each A voxel through B into C, then interpolate remount CT once."""

from pathlib import Path

import numpy as np
from scroll1447.volumes import Volume
from scrollphase import crop

from . import A, B, C, provenance


class _Tracked:
    def __init__(self, model):
        self.model = model
        self.within = []

    def __getattr__(self, key):
        return getattr(self.model, key)

    def old_to_new(self, xyz):
        b, c = self.model.stages(xyz)
        bounds = np.array([crop.XY_LIMITS, crop.XY_LIMITS, crop.SOURCES[B][2]])
        self.within.append(((b >= bounds[:, 0]) & (b <= bounds[:, 1])).all(1))
        return c


def extract(model, source, remount, origin, shape):
    """Strict crop. The source and B envelopes are support cautions, not tissue tests."""
    if (model.old_id, model.new_id) != (A, C):
        raise ValueError("Expected original A and remount C")
    capture = _Tracked(model)
    arrays, info = crop.extract(capture, source, remount, origin, shape)
    # With extrapolation disabled, the core always passes all A positions in C order.
    within = np.concatenate(capture.within).reshape(arrays["paired_valid"].shape)
    arrays["intermediate_in_envelope"] = within.astype("u1")
    arrays["paired_valid"] &= arrays["intermediate_in_envelope"]
    center = tuple(i // 2 for i in within.shape)
    if not arrays["paired_valid"][center]:
        raise ValueError("Centre lacks support in the B calibration envelope")
    info.update(
        hybrid=provenance(),
        paired_valid=int(arrays["paired_valid"].sum()),
        intermediate_id=B,
        intermediate_in_envelope=int(within.sum()),
        intermediate_box_xyz_inclusive=[list(crop.XY_LIMITS)] * 2 + [list(crop.SOURCES[B][2])],
        masks="paired_valid requires measured A and C and the A and B envelopes. "
        "intermediate_in_envelope is geometric only. B CT is not sampled.",
    )
    return arrays, info


class _OfflineVolume(Volume):
    def __init__(self, name, level, cache):
        path = Path(cache) / name / str(level) / "zarr.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing CT metadata {path}. Use --fetch-blocks.")
        super().__init__(name, level, cache)

    def read_block(self, idx):
        path = self.path / "blocks" / ("_".join(map(str, idx)) + ".bin")
        if not path.is_file():
            raise FileNotFoundError(f"Missing CT block {path}. Use --fetch-blocks.")
        return super().read_block(idx)


def save(model, cache, out, origin, shape, *, fetch_blocks=False):
    """Load the public block cache. Use only local files unless explicitly requested."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if Path(cache).resolve().is_relative_to(out.resolve()):
        raise ValueError("Keep the cache outside the new crop.")
    if not all(1 <= q <= crop.MAX_SIDE for q in shape):
        raise ValueError(f"Use positive sizes up to {crop.MAX_SIDE} voxels")
    cls = Volume if fetch_blocks else _OfflineVolume
    arrays, info = extract(model, cls("old", 0, cache), cls("dec", 0, cache), origin, shape)
    crop.write_crop(out, arrays, info)
    return info
