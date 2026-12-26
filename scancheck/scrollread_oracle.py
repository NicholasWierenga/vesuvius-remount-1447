"""Independent numerical oracle for the public PHerc1447 A0-to-C0 Move format.

No scan access, fitting, or dependency on the mapper being checked. See the
companion notes for the local linear system, support conventions and scope.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

TOLERANCE = 1e-5
A_SHAPE_XYZ = (8343, 8343, 24297)
C_SHAPE_XYZ = (8732, 8732, 23878)
_CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=np.intp)
_CHUNK = 8192


def _points(a):
    v = np.asarray(a, dtype=np.float64)
    if not v.ndim or v.shape[-1] != 3 or not np.isfinite(v).all():
        raise ValueError("Expected finite points with a final coordinate axis of length three")
    return v


def inside_xyz(xyz, shape_xyz):
    """Trilinear support includes the exact last voxel center on every axis."""
    q = np.asarray(xyz)
    shape = np.asarray(shape_xyz)
    if q.ndim < 1 or q.shape[-1] != 3 or shape.shape != (3,) or (shape < 1).any():
        raise ValueError("Expected XYZ positions and three positive shape components")
    return (np.isfinite(q) & (q >= 0) & (q <= shape - 1)).all(-1)


def _evaluate_nodes(nodes, positions, shifts, tree, pitch):
    """Compute local evaluation weights by solving the dual system directly."""
    count = min(40, len(positions))
    # Query exactly k neighbors. Asking for k+1 and slicing can break ties
    # differently. A separate query diagnoses ties without changing them.
    distances, indices = tree.query(nodes, k=count, workers=1)
    distances = distances.reshape(len(nodes), count)
    indices = indices.reshape(len(nodes), count)
    active = distances[:, 0] < 6 * pitch
    stats = Counter(nodes=len(nodes), active=int(active.sum()))
    stats["at_cutoff"] = int(np.sum(distances[:, 0] == 6 * pitch))
    if len(positions) > count and active.any():
        tail = tree.query(nodes[active], k=[count, count + 1], workers=1)[0]
        stats["neighbor_ties"] = int(np.sum(tail[:, 0] == tail[:, 1]))
    values = np.zeros((len(nodes), 3), dtype=np.float32)
    if active.any():
        near = np.sort(indices[active], axis=1)
        x = positions[near]
        r = len(near)
        system = np.ones((r, count + 1, count + 1), dtype=np.float64)
        system[:, -1, -1] = 0
        # Negative Euclidean distance with fixed smoothing on the diagonal.
        system[:, :-1, :-1] = -np.linalg.norm(x[:, :, None] - x[:, None, :], axis=-1)
        diag = np.arange(count)
        system[:, diag, diag] = 5.0
        rhs = np.ones((r, count + 1, 1))
        rhs[:, :-1, 0] = -np.linalg.norm(x - nodes[active, None], axis=-1)
        weights = np.linalg.solve(system, rhs)[:, :-1, 0]
        if not np.isfinite(weights).all():
            raise ArithmeticError("Nonfinite local interpolation weights")
        if np.max(np.abs(weights.sum(1) - 1)) > 1e-8:
            raise ArithmeticError("Constant reproduction failed")
        values[active] = np.einsum("bi,bij->bj", weights, shifts[near])
        stats["systems"] = r
    if not np.isfinite(values).all():
        raise ArithmeticError("Node shift exceeds finite float32 range")
    return values, active, stats


class Oracle:
    """Matrix, shift, control coordinates and displacement vectors are all ZYX."""

    def __init__(self, matrix, shift, apart=256, places=None, moves=None):
        self.matrix = np.array(matrix, dtype=float, copy=True)
        self.shift = np.array(shift, dtype=float, copy=True)
        if self.matrix.shape != (3, 3) or self.shift.shape != (3,):
            raise ValueError("Expected a 3 by 3 matrix and a three-component shift")
        if not np.isfinite(self.matrix).all() or not np.isfinite(self.shift).all():
            raise ValueError("Nonfinite affine coefficients")
        if int(apart) != apart or apart < 1:
            raise ValueError("Use positive integer lattice spacing")
        self.apart = int(apart)
        self._tree = None
        self._cache = {}
        self._count = Counter(nodes=0, active=0, systems=0, neighbor_ties=0, at_cutoff=0)
        if places is None and moves is None:
            return
        self._sites = _points(places).copy()
        self._values = _points(moves).copy()
        if self._sites.ndim != 2 or self._sites.shape != self._values.shape:
            raise ValueError("Expected matching N by 3 displacement observations")
        if not len(self._sites):
            return
        self._tree = KDTree(self._sites)
        self.low = self._sites.min(axis=0) - self.apart
        extent = self._sites.max(axis=0) + 2 * self.apart - self.low
        self.shape = np.ceil(extent / self.apart).astype(np.intp)

    def systems(self):
        """Counts of unique lattice nodes visited, including zero-weight corners."""
        return dict(self._count)

    def _nodes(self, indices):
        # Keep only the vertices reached by the supplied queries.
        keys, inverse = np.unique(
            np.ravel_multi_index(tuple(indices.T), self.shape), return_inverse=True
        )
        missing = np.asarray([k for k in keys if int(k) not in self._cache], dtype=np.intp)
        for i in range(0, len(missing), 128):
            ids = missing[i : i + 128]
            nodes = np.array(np.unravel_index(ids, self.shape)).T * self.apart + self.low
            values, active, stats = _evaluate_nodes(
                nodes, self._sites, self._values, self._tree, self.apart
            )
            self._count.update(stats)
            for k, value, used in zip(ids, values, active, strict=True):
                self._cache[int(k)] = (value.copy(), bool(used))
        entries = [self._cache[int(k)] for k in keys]
        values = np.array([v for v, _ in entries], dtype=float)
        use = np.array([a for _, a in entries], dtype=bool)
        return values[inverse], use[inverse]

    def _evaluate(self, zyx):
        points = _points(zyx)
        x = points.reshape(-1, 3)
        mapped = np.einsum("ij,nj->ni", self.matrix, x) + self.shift
        diagnostics = {
            k: np.zeros(len(x), bool) for k in ("outside_lattice", "zero_corner", "zero_all")
        }
        if self._tree is not None:
            for first in range(0, len(x), _CHUNK):
                part = slice(first, first + _CHUNK)
                g = (x[part] - self.low) / self.apart
                diagnostics["outside_lattice"][part] = ((g < 0) | (g > self.shape - 1)).any(1)
                # Extend the displacement field by its nearest edge. The affine
                # point, including any out-of-scan coordinates, remains unchanged.
                g = np.clip(g, 0, self.shape - 1)
                lo = np.minimum(np.floor(g).astype(np.intp), self.shape - 2)
                w = (g - lo)[:, None, :]
                alpha = np.prod(np.where(_CORNERS, w, 1 - w), axis=-1)
                corners = lo[:, None, :] + _CORNERS
                values, active = self._nodes(corners.reshape(-1, 3))
                active = active.reshape(-1, 8)
                diagnostics["zero_corner"][part] = ((alpha > 0) & ~active).any(1)
                diagnostics["zero_all"][part] = ~((alpha > 0) & active).any(1)
                corr = np.einsum("ni,nij->nj", alpha, values.reshape(-1, 8, 3))
                # Both the node table and the interpolated shift use binary32.
                mapped[part] += corr.astype(np.float32)
        result = mapped.reshape(points.shape)
        return result, {k: v.reshape(points.shape[:-1]) for k, v in diagnostics.items()}

    def _selected(self, zyx, valid, strict):
        p = np.asarray(zyx, dtype=float)
        if not p.ndim or p.shape[-1] != 3:
            raise ValueError("Expected points with a final axis of length three")
        ok = np.ones(p.shape[:-1], bool) if valid is None else np.asarray(valid)
        if ok.dtype != np.bool_ or ok.shape != p.shape[:-1]:
            raise ValueError("Expected Boolean validity with one bit per point")
        sensible = (np.isfinite(p) & (p >= 0)).all(axis=-1)
        if strict and np.any(ok & ~sensible):
            raise ValueError("Mask missing coordinates before mapping")
        selected = ok & sensible
        x = p.reshape(-1, 3)
        chosen = selected.ravel()
        y, info = self._evaluate(x[chosen])
        output = np.full(x.shape, np.nan)
        output[chosen] = y
        masks = {}
        for key, mask in info.items():
            full = np.zeros(len(x), bool)
            full[chosen] = mask
            masks[key] = full.reshape(p.shape[:-1])
        masks["invalid"] = ~selected
        return output.reshape(p.shape), masks

    def __call__(self, zyx, *, valid=None):
        return self._selected(zyx, valid, True)[0]

    def forward_xyz(self, xyz, *, valid=None):
        return self(np.asarray(xyz)[..., ::-1], valid=valid)[..., ::-1].copy()

    def diagnostics_xyz(self, xyz, *, valid=None):
        mapped, masks = self._selected(np.asarray(xyz)[..., ::-1], valid, False)
        masks["source_in_bounds"] = inside_xyz(xyz, A_SHAPE_XYZ) & ~masks["invalid"]
        masks["target_in_bounds"] = inside_xyz(mapped[..., ::-1], C_SHAPE_XYZ)
        masks["valid"] = masks["source_in_bounds"] & masks["target_in_bounds"]
        return masks

    def flags(self, zyx, *, valid=None):
        """Bits 1 clamped, 2 zeroed corner, 4 all zeroed, 8 invalid source."""
        _, m = self._selected(zyx, valid, False)
        return (
            m["outside_lattice"].astype(np.uint8)
            | (m["zero_corner"].astype(np.uint8) << 1)
            | (m["zero_all"].astype(np.uint8) << 2)
            | (m["invalid"].astype(np.uint8) << 3)
        )

    def flags_xyz(self, xyz, *, valid=None):
        return self.flags(np.asarray(xyz)[..., ::-1], valid=valid)


def load_oracle(fit, *, expected_sha256):
    """Read only a caller-pinned numeric NPZ. No object deserialization."""
    with Path(fit).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected_sha256:
            raise ValueError("Unexpected archive digest")
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            base = {"matrix", "shift", "apart"}
            if set(archive.files) not in (base, base | {"places", "moves"}):
                raise ValueError("Unexpected Move archive fields")
            args = {k: archive[k] for k in archive.files}
    if args["apart"].ndim != 0:
        raise ValueError("Expected scalar lattice pitch")
    args["apart"] = args["apart"].item()
    return Oracle(**args)


def compare_xyz(native, oracle, xyz):
    """Compare all supplied finite XYZ queries, without excluding extrapolation."""
    q = _points(xyz)
    x = q.reshape(-1, 3)
    if (x < 0).any():
        raise ValueError("Only nonnegative source XYZ positions may be checked")
    if len(x) == 0:
        raise ValueError("At least one point is required")
    result = Counter(
        points=len(x),
        outside_lattice=0,
        zero_corner=0,
        zero_all=0,
        source_outside=0,
        target_outside=0,
        support_disagreement=0,
    )
    maximum = np.zeros(3)
    for i in range(0, len(x), _CHUNK):
        p = x[i : i + _CHUNK]
        called = np.asarray(native.forward_xyz(p), dtype=np.float64)
        if called.shape != p.shape or not np.isfinite(called).all():
            raise ValueError("Invalid native XYZ output")
        reverse, masks = oracle._evaluate(p[:, ::-1])
        expected = reverse[:, ::-1]
        if not np.isfinite(expected).all():
            raise ValueError("Nonfinite oracle output")
        maximum = np.maximum(maximum, np.abs(called - expected).max(axis=0))
        for key, mask in masks.items():
            result[key] += int(mask.sum())
        result["source_outside"] += int((~inside_xyz(p, A_SHAPE_XYZ)).sum())
        target = inside_xyz(expected, C_SHAPE_XYZ)
        result["target_outside"] += int((~target).sum())
        result["support_disagreement"] += int((target != inside_xyz(called, C_SHAPE_XYZ)).sum())
    if maximum.max() > TOLERANCE or result["support_disagreement"]:
        raise ArithmeticError(
            f"Coordinate check failed: max absolute error {maximum.max():.12g}, "
            f"target support mismatches {result['support_disagreement']}"
        )
    return {
        **result,
        "max_abs_error": float(maximum.max()),
        "max_abs_xyz": maximum.tolist(),
        "atol": TOLERANCE,
        "rtol": 0.0,
    }
