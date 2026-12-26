"""Independent adapter for ericnyt's published atlas, unrounded level-zero XYZ."""
from __future__ import annotations

import json
import numpy as np
from scipy.spatial.distance import cdist

from .records841 import checked

BATCH = 4096


def _spline(field):
    center = np.asarray(field["centre"], dtype="f8")
    scale = float(field["scale"])
    return dict(center=center, scale=scale, knots=(np.asarray(field["control_points"])-center)/scale,
                weights=field["weights"], affine=field["affine"])


def _points(xyz):
    x = np.asarray(xyz, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite N x 3 XYZ voxel centers")
    return x


class _Map:
    """A fixed 3D -distance kernel added to a level-zero affine."""

    def __init__(self, matrix, offset, field):
        self.a = matrix
        self.b = offset
        self.c = np.asarray(field["center"], dtype=np.float64)
        self.s = float(field["scale"])
        self.u = np.asarray(field["knots"], dtype=np.float64)
        self.w = np.asarray(field["weights"], dtype=np.float64)
        self.linear = np.asarray(field["affine"], dtype=np.float64)
        if (self.c.shape != (3,) or self.s <= 0 or self.linear.shape != (4,3)
                or self.u.ndim != 2 or self.u.shape[1] != 3 or self.u.shape != self.w.shape):
            raise ValueError("Unexpected 3D parameter layout")

    def apply(self, xyz, derivative=False):
        x = _points(xyz)
        out = np.empty((len(x), 3, 3) if derivative else x.shape, dtype=np.float64)
        for start in range(0, len(x), BATCH):
            sl = slice(start, start+BATCH)
            row = x[sl]
            z = (row - self.c) / self.s
            r = cdist(z, self.u, metric="euclidean")
            if not derivative:
                design = np.column_stack((np.ones(len(row)), z))
                delta = (-r) @ self.w + design @ self.linear
                out[sl] = row @ self.a.T + self.b + delta
            else:
                # At exact coincidence the norm is not differentiable. The symmetric
                # directional derivative convention assigns zero to that term only.
                np.divide(-1.0, r, out=r, where=r != 0.)
                out[sl] = self.a + self.linear[1:].T / self.s
                for j in range(3):
                    dr = z[:, j, None] - self.u[None, :, j]
                    dr *= r
                    out[sl, :, j] += (dr @ self.w) / self.s
        return out


class Atlas841:
    def __init__(self, d):
        m = np.asarray(d["affine_f_to_d"], dtype=np.float64)
        if m.shape != (3, 4):
            raise ValueError("Expected the F0 to D0 affine")
        a, b = m[:, :3], m[:, 3]
        ai = np.linalg.inv(a)
        self._df = _Map(ai, -ai @ b, d["d_to_f"])
        self._fd = _Map(a, b, d["f_to_d"])

    def forward(self, xyz):
        """D0 survey to F0 fine. Inputs and outputs are N x 3 XYZ voxel centers."""
        return self._df.apply(xyz)

    def inverse(self, xyz):
        """F0 fine to D0 survey. This is the published forward atlas map."""
        return self._fd.apply(xyz)

    def jacobian(self, xyz, inverse=False):
        """N x 3 x 3 derivative, [sample, output axis, input axis]. D0->F0 by default."""
        return (self._fd if inverse else self._df).apply(xyz, derivative=True)


def load_model(path=None):
    record = json.loads(checked("atlas", path))
    d = record["deformation"]
    if d["model"] != "thin-plate-spline" or d["kernel"] != "-r":
        raise ValueError("Expected the frozen negative-distance map")
    return Atlas841(dict(affine_f_to_d=record["transformation_matrix"],
                         d_to_f=_spline(d["inverse"]), f_to_d=_spline(d)))
