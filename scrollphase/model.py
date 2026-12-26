"""Offline native-voxel mapping for the three PHerc. 1447 frames.

Use level-zero XYZ coordinates. This module neither reads nor predicts ink.
The polynomial and B-spline fields are calibrated from paired CT landmarks.
"""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates

ORIGINAL = "20250521151220"
RECON = "20261223155235"
REMOUNT = "20261223111419"
SHAPES = {ORIGINAL: (24297, 8343, 8343), RECON: (24298, 8343, 8343), REMOUNT: (23878, 8732, 8732)}
PARAMETERS = Path(__file__).with_name("pherc1447.npz")
PITCH = 1050.0
DETECTOR_CENTER = 4171.0
N_TERMS = 8
RADIAL_SCALE = 450.0


def wave_at(points, weights):
    """Smooth dependence on radius and angle relative to the recorded scan turn.

    Powers are damped at the axis, where azimuth is undefined. Use the center
    of the original detector, never a view's field-of-view midpoint.
    """
    x, y, z = points.T
    v = (x - DETECTOR_CENTER) + 1j * (y - DETECTOR_CENTER)
    r = np.abs(v)
    w = v * np.exp((-2j * np.pi / PITCH) * z) / np.hypot(r, RADIAL_SCALE)
    width = (np.hypot(r, 300) - 1700) / 2000
    t = v / np.hypot(r, 180)
    # Each slice of coefficients is ordered by Re(w^k), Im(w^k), k=1..K.
    basis = np.cumprod(np.repeat(w[:, None], N_TERMS, axis=1), axis=1)
    terms = np.column_stack([basis.real, basis.imag])
    out = terms @ weights[: 2 * N_TERMS] + (terms @ weights[2 * N_TERMS :]) * width[:, None]
    d = (out[:, 0] + 1j * out[:, 1]) * t
    return np.column_stack([d.real, d.imag, out[:, 2]])


class Field:
    """An affine map plus a cubic residual sampled on an XYZ lattice."""

    def __init__(self, params, key):
        self.affine = params[key + "_affine"].astype(float)
        self.inv = np.linalg.inv(self.affine[:3])
        self.step = params[key + "_step"].astype(float)
        self.coeff = params[key + "_coeff"]
        self.wave = params.get(key + "_wave")

    def forward(self, p):
        ijk = (p / self.step + 2).T
        out = p @ self.affine[:3] + self.affine[3]
        for k in range(3):
            out[:, k] += map_coordinates(
                self.coeff[k], ijk, order=3, mode="mirror", prefilter=False
            )
        if self.wave is not None:
            out += wave_at(p, self.wave)
        return out

    def inverse(self, q):
        p = (q - self.affine[3]) @ self.inv
        for _ in range(10):
            err = q - self.forward(p)
            if np.max(np.abs(err), initial=0) < 1.5e-5:
                return p
            p += err @ self.inv
        if np.max(np.abs(q - self.forward(p)), initial=0) > 1e-4:
            raise ValueError("Inverse failed to converge. Check source coordinates.")
        return p


def _points(xyz):
    p = np.asarray(xyz, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected a finite N by 3 array of native XYZ positions")
    return p


class Transfer:
    scroll = "PHerc1447"
    new_id = REMOUNT
    old_um = 8.640
    new_um = 8.139
    scale_ratio = new_um / old_um
    new_shape = SHAPES[REMOUNT]

    def __init__(self, source_id=ORIGINAL, path=PARAMETERS):
        if source_id not in (ORIGINAL, RECON):
            raise ValueError(f"Unknown source {source_id}")
        self.old_id = source_id
        self.old_shape = SHAPES[source_id]
        with np.load(path, allow_pickle=False) as params:
            self.recon = Field(params, "ab") if source_id == ORIGINAL else None
            self.remount = Field(params, "bc")

    def old_to_new(self, xyz, *, corrected=True):
        """Source to 99 keV. Caller must mask locations outside both volumes."""
        p = _points(xyz)
        if self.recon is not None:
            p = self.recon.forward(p)
        if not corrected:
            return p @ self.remount.affine[:3] + self.remount.affine[3]
        return self.remount.forward(p)

    def new_to_old(self, xyz, *, corrected=True):
        """99 keV to source by numerical inversion of the fitted fields."""
        q = _points(xyz)
        if not corrected:
            p = (q - self.remount.affine[3]) @ self.remount.inv
        else:
            p = self.remount.inverse(q)
        return self.recon.inverse(p) if self.recon is not None else p


@lru_cache(maxsize=2)
def load_model(scroll="PHerc1447"):
    """Use PHerc1447 for the May original and PHerc1447-sharp for its reconstruction."""
    keys = {"PHerc1447": ORIGINAL, "PHerc1447-sharp": RECON}
    if scroll not in keys:
        raise ValueError(f"Use one of {list(keys)}")
    return Transfer(keys[scroll])
