"""Official PHerc.841 R2 point map. Native voxel centers in XYZ, float64.

forward: D0 (survey) to F0 (fine), using the stored inverse deformation.
inverse: F0 to D0, using the published forward transformation.
No network access, image reads, parameter fitting or coordinate rounding.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

RECORD_SHA256 = "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
# Pin only the mathematical parameters as well, for private stripped copies.
_PARAMETER_SHA256 = "dd837f65e6b41c418ea11a648bec0a6f2338bd0c6e4fbbf056cf506bcec78f4e"
D_UM = 9.366
F_UM = 2.403
_BATCH = 4096


def _xyz(xyz):
    x = np.asarray(xyz, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite coordinates with final axis XYZ")
    return x


def f0_to_f2(xyz):
    return (_xyz(xyz) + .5) / 4 - .5


def f2_to_f0(xyz):
    return _xyz(xyz) * 4 + 1.5


class _Map:
    def __init__(self, linear, offset, params):
        self.linear, self.offset = linear, offset
        self.center = np.asarray(params["centre"], dtype=float)
        self.radius = float(params["scale"])
        self.control = np.asarray(params["control_points"], dtype=float)
        self.unit_control = (self.control - self.center) / self.radius
        self.weights = np.asarray(params["weights"], dtype=float)
        self.poly = np.asarray(params["affine"], dtype=float)
        self.positive = np.maximum(self.weights, 0)
        self.negative = np.maximum(-self.weights, 0)

    def __call__(self, xyz):
        p = _xyz(xyz)
        flat = p.reshape(-1, 3)
        out = np.empty_like(flat)
        for start in range(0, len(flat), _BATCH):
            sl = slice(start, start + _BATCH)
            x = flat[sl]
            u = (x - self.center) / self.radius
            poly = np.column_stack((np.ones(len(x)), u)) @ self.poly
            bend = poly - cdist(u, self.unit_control) @ self.weights
            out[sl] = x @ self.linear.T + self.offset + bend
        return out.reshape(p.shape)

    def jacobian(self, xyz):
        p = _xyz(xyz)
        flat = p.reshape(-1, 3)
        out = np.empty((len(flat), 3, 3))
        constant = self.linear + self.poly[1:].T / self.radius
        for start in range(0, len(flat), _BATCH):
            sl = slice(start, start + _BATCH)
            delta = flat[sl, None] - self.control
            dist = np.sqrt(np.einsum("...i,...i->...", delta, delta))
            # The radial norm has a cusp at a control. Use its symmetric derivative, zero.
            np.divide(delta, dist[..., None], out=delta, where=dist[..., None] != 0)
            out[sl] = constant - (self.weights.T @ delta) / self.radius
        return out.reshape((*p.shape, 3))

    def interval_norm(self, gaps):
        """Norm bound on weighted sums of independent terms in [0,gap_i]."""
        bounds = np.maximum(gaps @ self.positive, gaps @ self.negative) / self.radius
        return np.linalg.norm(bounds, axis=-1)


class R2:
    def __init__(self, params):
        m = np.asarray(params["transformation_matrix"], dtype=float)
        d = params["deformation"]
        reverse = np.linalg.inv(m[:, :3])
        self._d_to_f = _Map(reverse, -reverse @ m[:, 3], d["inverse"])
        self._f_to_d = _Map(m[:, :3], m[:, 3], d)

    def forward(self, xyz):
        """D0 XYZ to F0 XYZ."""
        return self._d_to_f(xyz)

    def inverse(self, xyz):
        """F0 XYZ to D0 XYZ."""
        return self._f_to_d(xyz)

    def affine(self, xyz, inverse=False):
        """The official bare affine for the corresponding direction."""
        m = self._f_to_d if inverse else self._d_to_f
        return _xyz(xyz) @ m.linear.T + m.offset

    def jacobian(self, xyz, inverse=False):
        """Shape (..., output XYZ, input XYZ), symmetric convention at a control."""
        m = self._f_to_d if inverse else self._d_to_f
        return m.jacobian(xyz)

    def tangent_bound(self, xyz, radius, inverse=False):
        """Upper bound in output voxels on the tangent error within each input ball."""
        m = self._f_to_d if inverse else self._d_to_f
        p = _xyz(xyz)
        r = float(radius)
        if not np.isfinite(r) or r < 0:
            raise ValueError("Expected a nonnegative finite radius")
        x = p.reshape(-1, 3)
        out = np.empty(len(x))
        for start in range(0, len(x), _BATCH):
            sl = slice(start, start + _BATCH)
            dist = cdist(x[sl], m.control)
            gap = np.full_like(dist, r)
            near, far = (dist > 0) & (2*dist < r), (dist > 0) & (2*dist >= r)
            gap[near] = 2 * (r - dist[near])
            gap[far] = r*r/(2 * dist[far])
            out[sl] = m.interval_norm(gap)
        return out.reshape(p.shape[:-1])


def _parameters(record):
    fields = ("centre", "scale", "control_points", "weights", "affine")
    d = record["deformation"]
    params = {k:record[k] for k in ("schema_version", "fixed_volume", "transformation_matrix")}
    params["deformation"] = {k:d[k] for k in ("model", "kernel", *fields)}
    params["deformation"]["inverse"] = {k:d["inverse"][k] for k in fields}
    return params


def load(path):
    """Load an official R2 transform.json, or the exact same projected parameters."""
    params = _parameters(json.loads(Path(path).read_bytes()))
    normalized = json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(normalized).hexdigest() != _PARAMETER_SHA256:
        raise ValueError("Expected the exact PHerc.841 20260319124803-to-20250821151531-r2 map")
    return R2(params)
