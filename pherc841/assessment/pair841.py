"""PHerc. 841 public geometry and role-checked native block reader.

Block addresses and point inputs are XYZ. Arrays returned by read are ZYX.
The two working scales are survey D0 and zoom F2. Point maps return native L0.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import threading
from uuid import uuid4

import google_crc32c
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import vc_delta3d

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("PHERC841_CACHE", Path.cwd() / "cache" / "pherc841")).expanduser().resolve()
DATA = CACHE / "records"
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/"
D = "20250821151531"
F = "20260319124803"
SHAPE_XYZ = {"D": np.array([7703, 7703, 19400]), "F": np.array([7618, 7618, 3781])}
F0_SHAPE_XYZ = np.array([30469, 30469, 15121])
PATHS = {
    "D": "volumes/20250821151531-9.366um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/",
    "F": "volumes/20260319124803-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/2/",
}
SHARDS = {"D": 16, "F": 8}
ROLES = ("train", "dev", "eval", "reserve", "surface")
MAP_SHA = "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
if not (DATA / "map_transform.json").is_file():
    raise FileNotFoundError(f"Run prepare841.py --fetch first. Missing R2 under {DATA}")
_raw = (DATA / "map_transform.json").read_bytes()
if hashlib.sha256(_raw).hexdigest() != MAP_SHA:
    raise ValueError("R2 data changed")
R2 = json.loads(_raw)
M = np.eye(4)
M[:3] = R2["transformation_matrix"]
MI = np.linalg.inv(M)
LINEAR_D_TO_F2 = MI[:3, :3] / 4
FIT_D = np.array(R2["fixed_landmarks"])
FIT_F = np.array(R2["moving_landmarks"])


def f2(xyz):
    return (np.asarray(xyz) + .5) / 4 - .5


def f0(xyz):
    return np.asarray(xyz) * 4 + 1.5


def prior(xyz, inverse=False, *, affine=False):
    """D0→F0 by default. inverse=True means F0→D0. XYZ arrays (...,3)."""
    x = np.asarray(xyz, dtype=float)
    if x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite XYZ points")
    p = x.reshape(-1, 3)
    m = M if inverse else MI
    y = p @ m[:3, :3].T + m[:3, 3]
    if not affine:
        s = R2["deformation"] if inverse else R2["deformation"]["inverse"]
        v = (p - s["centre"]) / s["scale"]
        cp = (np.asarray(s["control_points"]) - s["centre"]) / s["scale"]
        w, a = np.asarray(s["weights"]), np.asarray(s["affine"])
        for start in range(0, len(p), 2048):
            sel = slice(start, start + 2048)
            y[sel] += a[0] + v[sel] @ a[1:] - cdist(v[sel], cp) @ w
    return y.reshape(x.shape)


@lru_cache(maxsize=32768)
def _hash(x, y, z):
    b = hashlib.sha256(f"PHerc0841-v1/{x}/{y}/{z}".encode("ascii")).digest()
    n = int.from_bytes(b[:8], "big") % 100
    return 0 if n < 58 else 1 if n < 66 else 2 if n < 78 else 3 if n < 86 else 4


def _indices(a):
    raw = np.asarray(a)
    if raw.shape[-1] != 3 or raw.dtype.kind not in "iu":
        raise ValueError("Use integer XYZ index triples")
    return raw.astype(np.int64, copy=False)


def cube_roles(ijk):
    a = _indices(ijk)
    code = np.fromiter((_hash(int(x), int(y), int(z)) for x, y, z in a.reshape(-1, 3)), dtype=np.int8)
    return np.asarray(ROLES)[code].reshape(a.shape[:-1])


def cubes(frame, ijk):
    if frame not in SHAPE_XYZ:
        raise ValueError("Use D or F")
    q = 64 * _indices(ijk) + 31.5
    if frame == "F":
        q = prior(f0(q), inverse=True)
    return np.floor((q + .5) / 256).astype(np.int64)


def block_roles(frame, ijk):
    return cube_roles(cubes(frame, ijk))


def full(frame, ijk):
    ix = _indices(ijk)
    return ((ix >= 0) & ((ix + 1) * 64 <= SHAPE_XYZ[frame])).all(axis=-1)


def _pool(role):
    domain = np.array([[1280, 5888], [1536, 5888], [12800, 16640]])
    axes = [np.arange(a // 64, b // 64) for a, b in domain]
    d = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    d = d[block_roles("D", d) == role]
    if role in ("eval", "reserve"):
        # Apply the full source-neighborhood check before evaluating the spline.
        d = d[neighborhood("D", d, role)]
    d = d[cKDTree(FIT_D).query(64 * d + 31.5, p=np.inf, workers=1)[0] <= 640]
    f = np.floor((f2(prior(64 * d + 31.5)) + .5) / 64).astype(int)
    keep = full("F", f) & (block_roles("F", f) == role)
    return np.stack([d[keep], f[keep]], axis=1)


def pool(role):
    if role not in ("train", "dev", "surface"):
        raise ValueError("The held-out pools are not part of the shared fitting API")
    return _pool(role)


def neighborhood(frame, ix, role):
    offsets = np.stack(np.meshgrid(*([np.arange(-1, 2)] * 3), indexing="ij"), axis=-1).reshape(-1, 3)
    q = _indices(ix).reshape(-1, 1, 3) + offsets
    unique, back = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)
    yes = full(frame, unique) & (block_roles(frame, unique) == role)
    return yes[back].reshape(len(q), 27).all(axis=1)


_thread = threading.local()


def _range(url, field):
    if not hasattr(_thread, "session"):
        session = requests.Session()
        retry = Retry(total=4, backoff_factor=.4, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        _thread.session = session
    with _thread.session.get(url, headers={"Range": "bytes=" + field, "Accept-Encoding": "identity"},
                             timeout=(15, 45), stream=True) as response:
        if response.status_code == 404:
            return b""
        if response.status_code != 206:
            raise OSError(f"Expected an S3 range response, got {response.status_code}")
        return response.content


def _cache(path, fn):
    if path.is_file():
        return path.read_bytes()
    if os.environ.get("PHERC841_OFFLINE") == "1":
        raise FileNotFoundError(f"Offline. Missing cache entry {path}")
    b = fn()
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    tmp.write_bytes(b)
    try:
        os.replace(tmp, path)
    except PermissionError:
        if not path.is_file() or path.read_bytes() != b:
            raise
        tmp.unlink()
    return b


def _read(frame, ijk, role, cache):
    ix = _indices(ijk)
    if ix.shape != (3,) or not full(frame, ix) or block_roles(frame, ix).item() != role:
        raise ValueError(f"Blocked out-of-range or wrong-role {frame} block {ix.tolist()} for {role}")
    root = cache / role / frame
    zyx = ix[::-1]
    n = SHARDS[frame]
    shard = zyx // n
    signature = "_".join(map(str, shard))
    url = BUCKET + PATHS[frame] + "c/" + signature.replace("_", "/")

    def obtain():
        raw = _cache(root / "index" / (signature + ".bin"), lambda: _range(url, f"-{16*n**3+4}"))
        if not raw:
            return b""
        if len(raw) != 16 * n**3 + 4 or google_crc32c.value(raw[:-4]) != int.from_bytes(raw[-4:], "little"):
            raise ValueError("Shard index CRC32C mismatch")
        data = np.frombuffer(raw[:-4], dtype="<u8").reshape(n, n, n, 2)
        offset, size = map(int, data[tuple(zyx % n)])
        if offset == size == 2**64 - 1:
            return b""
        if not 0 < size < 4 * 64**3:
            raise ValueError("Unexpected chunk size")
        payload = _range(url, f"{offset}-{offset+size-1}")
        if len(payload) != size:
            raise OSError("Truncated block")
        return payload

    b = _cache(root / "blocks" / ("_".join(map(str, zyx)) + ".bin"), obtain)
    if not b:
        return np.zeros((64,) * 3, dtype=np.uint8)
    return np.frombuffer(vc_delta3d.decompress(b, 64**3), dtype=np.uint8).reshape((64,) * 3)


def read(frame, ijk, role):
    """Single 64³ native ZYX array. No holdout payloads via this entry point."""
    if role not in ("train", "dev", "surface"):
        raise ValueError("Private roles are closed")
    return _read(frame, ijk, role, CACHE)
