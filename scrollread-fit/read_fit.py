"""Read a local PHerc1447 ScrollRead 'second' transform in native XYZ voxels.

Upstream forward convention: phantom755/scrollread, move.py at
f167a1db886796084370361e2ea4011c3ff731ba. The iterative inverse is an
additional numerical operation. No volume, network or torch dependency.
"""
from __future__ import annotations

import hashlib
import io
import json
from operator import index
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


SOURCE = "f167a1db886796084370361e2ea4011c3ff731ba"


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _points(xyz):
    p = np.asarray(xyz, dtype=np.float64)
    _check(p.ndim and p.shape[-1] == 3 and np.isfinite(p).all(), "Need finite XYZ points")
    return p


def _residual_grid(centers, displacement, spacing):
    """Reconstruct the saved Move's interpolation grid, in its internal ZYX order."""
    origin = centers.min(axis=0) - spacing
    extent = np.ceil((centers.max(axis=0) + 2*spacing - origin) / spacing)
    _check((extent >= 3).all() and np.prod(extent) <= 2_000_000, "Invalid grid dimensions")
    shape = tuple(extent.astype(int))
    tree = cKDTree(centers)
    radial = RBFInterpolator(centers, displacement, kernel="linear", smoothing=5.,
                             neighbors=min(40, len(centers)))
    grid = np.zeros((*shape, 3), dtype=np.float32)
    # The six-spacing cutoff applies to grid nodes, not to the query points.
    flat = grid.reshape(-1, 3)
    for start in range(0, len(flat), 8192):
        values = flat[start:start+8192]
        ijk = np.unravel_index(np.arange(start, start+len(values)), shape)
        nodes = origin + spacing*np.column_stack(ijk)
        keep = tree.query(nodes, workers=1)[0] < 6*spacing
        if np.any(keep):
            values[keep] = radial(nodes[keep])
    _check(np.isfinite(grid).all(), "Invalid interpolated field")
    return origin, grid


class Fit:
    """PHerc1447 A0 (20250521151220) to C0 (20261223111419), and back."""

    def __init__(self, params, sha256):
        self.sha256 = sha256
        m, b, h = (params[key] for key in ("matrix", "shift", "apart"))
        _check(m.shape == (3, 3) and b.shape == (3,), "Expected a 3x3 matrix and 3-vector")
        _check(h.ndim == 0 and float(h) == int(h) and int(h) > 0, "Expected positive integer apart")
        self._m, self._b, self._h = m.astype(float), b.astype(float), int(h)
        self._inv = np.linalg.inv(self._m)
        self._grid = None
        if "places" in params:
            x, v = params["places"], params["moves"]
            _check(x.ndim == 2 and x.shape[1] == 3 and x.shape == v.shape, "Expected paired N x 3 records")
            if len(x):
                self._origin, self._grid = _residual_grid(x, v, self._h)

    def _delta(self, zyx):
        if self._grid is None or not len(zyx):
            return np.zeros_like(zyx)
        coords = ((zyx - self._origin)/self._h).T
        # Preserve the upstream float32 rounding before addition to the affine.
        return np.column_stack([map_coordinates(self._grid[..., k], coords, order=1,
                                                mode="nearest", prefilter=False) for k in range(3)])

    def forward(self, xyz):
        """A0 to C0. No clipping, rounding, or extra pitch scaling."""
        p = _points(xyz)
        x = p.reshape(-1, 3)[:, ::-1]
        y = x @ self._m.T + self._b + self._delta(x)
        _check(np.isfinite(y).all(), "Nonfinite forward map")
        return y[:, ::-1].reshape(p.shape)

    def inverse(self, xyz, *, tol=1e-5, max_steps=64):
        """C0 to A0. Reject if any forward residual exceeds tol in C0 voxels."""
        steps = index(max_steps)
        _check(steps > 0 and np.isfinite(tol) and tol > 0, "Invalid inverse settings")
        p = _points(xyz)
        y = p.reshape(-1, 3)[:, ::-1]
        affine = (y-self._b) @ self._inv.T
        x = affine - self._delta(affine) @ self._inv.T
        active = np.arange(len(x))
        for k in range(steps):
            d = self._delta(x[active])
            residual = x[active] @ self._m.T + self._b + d - y[active]
            _check(np.isfinite(residual).all(), "Nonfinite inverse residual")
            pending = np.linalg.norm(residual, axis=-1) > tol
            active = active[pending]
            if not len(active):
                return x[:, ::-1].reshape(p.shape)
            if k+1 < steps:
                x[active] = affine[active] - d[pending] @ self._inv.T
        raise ValueError(f"Inverse tolerance not met for {len(active)} point(s)")


def _read(path, expected=None):
    name = str(path)
    _check("://" not in name and not name.replace(chr(92), "/").startswith("//"), "Local files only")
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if expected is not None:
        _check(isinstance(expected, str) and actual == expected.lower(),
               "SHA-256 mismatch for " + Path(path).name)
    return data, actual


def _locked_sha(lock, lock_sha256, preflight):
    record = json.loads(_read(lock, lock_sha256)[0])
    folder = Path(lock).parent
    plan = Path(__file__).with_name("preflight.json") if preflight is None else preflight
    settings = _read(plan)[1]
    _check(record["site"] == "PHerc1447" and record["source"] == SOURCE
           and record["settings"] == settings, "Wrong site, revision or preflight")
    files = record["files"]
    docs = []
    for name in ("input.json", "receipt.json"):
        _check(isinstance(files[name], str), "Missing digest for " + name)
        docs.append(json.loads(_read(folder/name, files[name])[0]))
    spec, receipt = docs
    _check(spec["site"] == receipt["site"] == "PHerc1447" and spec["source"] == SOURCE
           and spec["plan_sha256"] == settings, "Inconsistent input metadata")
    for (path, level, pitch), (scan, um) in zip(spec["targets"], (("20250521151220", 8.64),
                                              ("20261223111419", 8.139)), strict=True):
        _check(Path(path).name.split("-")[0] == scan and level == 0 and pitch == um,
               "Expected native A0 to C0 in that order")
    pin = files["second.npz"]
    _check(isinstance(pin, str) and receipt["sha256"] == pin, "Inconsistent archive digest")
    return pin


def load(path=None, *, expected_sha256=None, lock=None, lock_sha256=None, preflight=None):
    """Load a local Move. All supplied pins and lock dependencies are verified first.

    With no path use second.npz beside the lock or fit/PHerc1447/second.npz.
    The lock's settings digest refers to preflight.json beside this module.
    """
    if lock is None:
        _check(lock_sha256 is None and preflight is None, "Supply lock with lock options")
        if path is None:
            path = "fit/PHerc1447/second.npz"
    else:
        pin = _locked_sha(lock, lock_sha256, preflight)
        if expected_sha256 is not None:
            _check(isinstance(expected_sha256, str) and expected_sha256.lower() == pin,
                   "Expected archive hash differs from lock")
        expected_sha256 = pin
        if path is None:
            path = Path(lock).parent / "second.npz"
    data, actual = _read(path, expected_sha256)
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        keys = {"matrix", "shift", "apart"}
        _check(len(set(archive.files)) == len(archive.files)
               and set(archive.files) in (keys, keys | {"places", "moves"}), "Unexpected Move fields")
        params = {k: archive[k] for k in archive.files}
    _check(all(a.dtype.kind in "iuf" and np.isfinite(a).all() for a in params.values()),
           "Expected finite numeric parameters")
    return Fit(params, actual)
