"""Read the three published PHerc. 841 level-0 survey / fine TIFXYZ grid pairs.

Only mesh coordinates, mesh metadata and array shape headers are used. All
positions are XYZ voxel coordinates indexed by [row, column] in the original
parameter grid. All shape constants for volumes are in ZYX array order.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent


def configured_cache():
    """Prefer an explicit mesh cache, then the shared records cache's sibling."""
    explicit = os.environ.get("PHERC841_MESH_CACHE")
    shared = os.environ.get("PHERC841_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    if shared:
        return Path(shared).expanduser() / "meshes"
    return Path.cwd()/"cache"/"pherc841"/"meshes"


DEFAULT_CACHE = configured_cache()
MANIFEST_SHA256 = "152e52f3ed89707174f27bcdcf509f9a38556b08684725467f936f36fff986a4"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/"
SEGMENTS = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
D_ID, F_ID = "20250821151531", "20260319124803"
D_UM, F_UM = 9.366, 2.403
F2_UM = 4 * F_UM
D0_SHAPE_ZYX = (19400, 7703, 7703)
F0_SHAPE_ZYX = (15121, 30469, 30469)
F2_SHAPE_ZYX = (3781, 7618, 7618)
SHAPES = {"D0": D0_SHAPE_ZYX, "F0": F0_SHAPE_ZYX, "F2": F2_SHAPE_ZYX}
GRID_SHAPES = dict(zip(SEGMENTS, ((211, 238), (232, 236), (188, 245))))


def _sources():
    headers = {
        "D0": f"{D_ID}-9.366um-1.2m-113keV-masked.zarr/0/.zarray",
        "F0": f"{F_ID}-2.403um-0.2m-77keV-masked.zarr/0/.zarray",
        "F2": f"{F_ID}-2.403um-0.2m-77keV-masked.zarr/2/.zarray",
    }
    paths = {k+".zarray": BASE+"volumes/"+v for k, v in headers.items()}
    for seg in SEGMENTS:
        prefix = BASE+f"segments/{seg}/mesh/{seg[:14]}-on-"
        for key, postfix in (("D0", D_ID+"-9.366um"), ("F0", F_ID+"-2.403um-t2")):
            for f in ("meta.json", "x.tif", "y.tif", "z.tif"):
                paths[f"{seg}/{key}/{f}"] = prefix + postfix + ".tifxyz/" + f
    return paths


def manifest():
    """Check normalized manifest hash and the exact set of allowed objects."""
    text = (HERE / "manifest.csv").read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Mesh manifest changed")
    table = list(csv.DictReader(io.StringIO(text)))
    if len(table) != 27 or {r["file"]: r["url"] for r in table} != _sources():
        raise ValueError("Unknown object in mesh manifest")
    return {r["file"]: r for r in table}


def _verify(data, spec):
    if len(data) != int(spec["bytes"]) or sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Source length or hash mismatch: {spec['file']}")
    return data


def _read(cache, spec):
    if cache is None:
        raise ValueError("Supply a mesh cache path or set PHERC841_MESH_CACHE")
    path = Path(cache) / spec["file"]
    with path.open("rb") as f:
        return _verify(f.read(int(spec["bytes"])+1), spec)


def fetch_meshes(cache=DEFAULT_CACHE):
    """Explicit opt-in download. Sequential requests, no image volume payloads."""
    if cache is None:
        raise ValueError("Supply a mesh cache path or set PHERC841_MESH_CACHE")
    import requests

    with requests.Session() as session:
        for name, spec in manifest().items():
            dst = Path(cache) / name
            if dst.exists():
                _read(cache, spec)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(4):
                try:
                    with session.get(spec["url"], stream=True, timeout=(10, 30),
                                     allow_redirects=False) as response:
                        if response.status_code != 200:
                            raise OSError(f"HTTP {response.status_code} for {name}")
                        data = response.raw.read(int(spec["bytes"])+1)
                        if len(data) != int(spec["bytes"]):
                            raise OSError(f"Length mismatch for {name}")
                except (requests.RequestException, OSError):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
                    continue
                _verify(data, spec)
                tmp = dst.with_name(dst.name+".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                break


def valid_xyz(xyz):
    """A missing node is (-1,-1,-1). A negative Z alone is real geometry."""
    a = np.asarray(xyz)
    if a.ndim < 1 or a.shape[-1] != 3:
        raise ValueError("Expected a final XYZ axis")
    return np.isfinite(a).all(-1) & ~(a == -1).all(-1)


def in_bounds(xyz, shape_zyx, margin=0):
    """Continuous sample centers, inclusive, optional symmetric voxel margin."""
    a = np.asarray(xyz)
    if len(shape_zyx) != 3 or not np.isfinite(margin) or margin < 0:
        raise ValueError("Need a ZYX shape and nonnegative finite margin")
    hi = np.asarray(shape_zyx[::-1], dtype=float) - 1 - margin
    return valid_xyz(a) & ((a >= margin) & (a <= hi)).all(-1)


def fine_level2(f0):
    """Convert full fine XYZ to level 2. Preserve native missing-node triplets."""
    x = np.asarray(f0, dtype=np.float64)
    valid = valid_xyz(x)
    return np.where(valid[..., None], (x+0.5)/4-0.5, x)


def _frozen(a):
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class Pair:
    segment: str
    d0: np.ndarray
    f0: np.ndarray
    d_valid: np.ndarray
    f_valid: np.ndarray
    d_in_bounds: np.ndarray
    f_in_bounds: np.ndarray
    f2: np.ndarray
    f2_in_bounds: np.ndarray

    @property
    def valid(self):
        """Joint mesh existence, including geometrically defined out-of-field points."""
        return self.d_valid & self.f_valid

    @property
    def support(self):
        """All three sample centers have support. Test any search windows separately."""
        return self.d_in_bounds & self.f_in_bounds & self.f2_in_bounds


def _mesh(cache, specs, segment, key):
    prefix = f"{segment}/{key}/"
    meta = json.loads(_read(cache, specs[prefix+"meta.json"]))
    scale = 0.05 if key == "D0" else 0.05*F_UM/D_UM
    if (meta.get("format") != "tifxyz" or meta.get("type") != "seg"
            or not np.allclose(meta["scale"], [scale, scale], rtol=1e-12, atol=0)):
        raise ValueError(f"Unexpected TIFXYZ metadata: {prefix}")
    arrays = []
    for axis in "xyz":
        source = _read(cache, specs[prefix+axis+".tif"])
        a = tifffile.imread(io.BytesIO(source), maxworkers=1)
        if a.shape != GRID_SHAPES[segment] or a.dtype != np.float32:
            raise ValueError(f"Unexpected array shape or dtype: {prefix}{axis}")
        arrays.append(a)
    xyz = np.stack(arrays, axis=-1)
    valid = valid_xyz(xyz)
    extrema = np.stack([xyz[valid].min(0), xyz[valid].max(0)])
    if not np.allclose(extrema, meta["bbox"], rtol=0, atol=1.e-4):
        raise ValueError(f"XYZ axis or extent mismatch: {prefix}")
    return _frozen(xyz), _frozen(valid)


def load_pair(segment, cache=DEFAULT_CACHE):
    """Read one hash-verified pair offline, preserving raw float32 XYZ and UV holes."""
    if segment not in SEGMENTS:
        raise ValueError(f"Expected a full segment ID from SEGMENTS, got {segment!r}")
    specs = manifest()
    for key, expected in SHAPES.items():
        header = json.loads(_read(cache, specs[key+".zarray"]))
        if tuple(header["shape"]) != expected:
            raise ValueError(f"Unexpected {key} ZYX shape")
    d, dv = _mesh(cache, specs, segment, "D0")
    f, fv = _mesh(cache, specs, segment, "F0")
    if not np.array_equal(dv, fv):
        raise ValueError("Pair no longer has corresponding UV holes")
    f2 = _frozen(fine_level2(f))
    return Pair(segment, d, f, dv, fv, _frozen(in_bounds(d, D0_SHAPE_ZYX)),
                _frozen(in_bounds(f, F0_SHAPE_ZYX)), f2, _frozen(in_bounds(f2, F2_SHAPE_ZYX)))


def describe(pair):
    return dict(segment=pair.segment, grid_hw=list(pair.d_valid.shape),
                mesh_nodes=int(pair.valid.sum()), holes=int((~pair.valid).sum()),
                d0_outside=int((pair.d_valid & ~pair.d_in_bounds).sum()),
                f0_outside=int((pair.f_valid & ~pair.f_in_bounds).sum()),
                f2_outside=int((pair.f_valid & ~pair.f2_in_bounds).sum()),
                f0_min_z=float(pair.f0[pair.f_valid,2].min()),
                supported_centers=int(pair.support.sum()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing manifest objects")
    args = parser.parse_args()
    if args.cache is None:
        parser.error("Supply --cache or set PHERC841_MESH_CACHE or PHERC841_CACHE")
    if args.fetch:
        fetch_meshes(args.cache)
    print(json.dumps([describe(load_pair(s, args.cache)) for s in SEGMENTS], indent=2))

