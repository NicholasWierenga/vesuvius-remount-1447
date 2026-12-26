"""Geometry-only audit of mapped PHerc1447 texture patches.

Arrays have shape [site, N=9, V=17, U=17, XYZ=3] in level-zero frame voxels.
Only the source has 8.64 µm pitch. All other arrays must be in C (8.139 µm).
No image intensities, outcomes or candidate models are used here.
"""

import hashlib

import numpy as np

LOCK = "7d96f3c5fe7b3beb0825606f1cd1cc354fd8e63eaf70e9f3f11726388d0e5595"
A_UM, C_UM = 8.64, 8.139
LATTICE = (9, 17, 17, 3)
INTERIOR = 7 * 15 * 15


def _require(test, message):
    if not test:
        raise ValueError(message)


def patch_metrics(points):
    """Return small per-site summaries only. A signed spacing can be negative."""
    q = np.asarray(points, dtype=np.float64)
    _require(q.ndim == 5 and q.shape[1:] == LATTICE, "Expected [batch,9,17,17,3]")
    # Central differences on the common interior. The source is right-handed.
    du = (q[:, 1:-1, 1:-1, 2:] - q[:, 1:-1, 1:-1, :-2]) * 0.5
    dv = (q[:, 1:-1, 2:, 1:-1] - q[:, 1:-1, :-2, 1:-1]) * 0.5
    dn = (q[:, 2:, 1:-1, 1:-1] - q[:, :-2, 1:-1, 1:-1]) * 0.5
    area = np.cross(du, dv)
    scale = np.linalg.norm(area, axis=-1)
    det = np.sum(area * dn, axis=-1)
    transverse = np.linalg.norm(np.cross(area, dn), axis=-1)
    usable = np.isfinite(det) & np.isfinite(scale) & (scale > 0)
    axis_ok = usable & np.isfinite(transverse) & (np.linalg.norm(dn, axis=-1) > 0)
    angle = np.where(axis_ok, np.degrees(np.arctan2(transverse, det)), np.nan)
    spacing = np.divide(det * C_UM, scale, out=np.full_like(det, np.nan), where=usable)
    pct = 100 * np.abs(spacing / A_UM - 1)

    def flat(values):
        return values.reshape(len(q), INTERIOR)

    def count(values):
        return np.count_nonzero(flat(values), axis=1)

    return {
        "angle_deg": np.median(flat(angle), axis=1),
        "max_angle_deg": flat(angle).max(1),
        "spacing_um": np.median(flat(spacing), axis=1),
        "spacing_abs_pct": np.median(flat(pct), axis=1),
        "max_spacing_abs_pct": flat(pct).max(1),
        "negative": count(det < 0),
        "nonpositive": count(det <= 0),
        "undefined": count(~axis_ok),
        "any_gt10deg": count(angle > 10) > 0,
        "any_outside10pct": count((spacing < 0.9 * A_UM) | (spacing > 1.1 * A_UM)) > 0,
        "any_outside20pct": count((spacing < 0.8 * A_UM) | (spacing > 1.2 * A_UM)) > 0,
        "nonfinite_coordinates": (~np.isfinite(q)).reshape(len(q), -1).any(1),
    }


def _summarize(x):
    def quantile(name, p):
        a = x[name]
        valid = np.isfinite(a)
        return float(np.quantile(a[valid], p)) if valid.any() else None

    def sites(name):
        return int(np.count_nonzero(x[name]))

    return {
        "sites": len(x["angle_deg"]),
        "angle_complete_sites": int(np.isfinite(x["angle_deg"]).sum()),
        "spacing_complete_sites": int(np.isfinite(x["spacing_um"]).sum()),
        "median_site_median_angle_deg": quantile("angle_deg", 0.5),
        "p95_site_max_angle_deg": quantile("max_angle_deg", 0.95),
        "median_site_median_signed_spacing_um": quantile("spacing_um", 0.5),
        "median_site_median_abs_spacing_error_pct": quantile("spacing_abs_pct", 0.5),
        "p95_site_max_abs_spacing_error_pct": quantile("max_spacing_abs_pct", 0.95),
        "sites_any_gt10deg": sites("any_gt10deg"),
        "sites_any_outside10pct": sites("any_outside10pct"),
        "sites_any_outside20pct": sites("any_outside20pct"),
        "sites_any_negative_det": sites("negative"),
        "sites_any_nonpositive_det": sites("nonpositive"),
        "sites_any_undefined_axis": sites("undefined"),
        "sites_nonfinite_coordinates": sites("nonfinite_coordinates"),
        "nonpositive_det_positions": int(x["nonpositive"].sum()),
        "undefined_axis_positions": int(x["undefined"].sum()),
    }


class GeometryAudit:
    """Accept one or more synchronized route batches, then call summary once."""

    def __init__(self, src):
        ids = np.asarray(src["id"])
        _require(
            ids.shape == (1536,)
            and ids.dtype.kind in "iu"
            and hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == LOCK,
            "Unexpected site IDs",
        )
        self.mesh = np.asarray(src["segment_idx"]).copy()
        _require(
            np.array_equal(self.mesh, np.repeat(np.arange(6), 256)),
            "Unexpected mesh order",
        )
        self.origin = np.asarray(src["xyz"], float).copy()
        self.frame = np.stack([src[k] for k in ("u", "v", "n")], axis=1).astype(float)
        _require(
            self.origin.shape == (1536, 3) and self.frame.shape == (1536, 3, 3),
            "Expected XYZ source frames",
        )
        _require(
            np.isfinite(self.origin).all()
            and np.allclose(
                self.frame @ self.frame.transpose(0, 2, 1),
                np.eye(3),
                atol=1e-10,
                rtol=0,
            ),
            "Invalid source coordinates or frame",
        )
        _require(
            np.allclose(
                np.cross(self.frame[:, 0], self.frame[:, 1]),
                self.frame[:, 2],
                atol=1e-10,
                rtol=0,
            ),
            "Source frame must satisfy u cross v = n",
        )
        n, v, u = np.mgrid[-4:5, -8:9, -8:9]
        self.offsets = np.stack([u, v, n], axis=-1).reshape(-1, 3)
        self.seen = np.zeros(len(ids), bool)
        self.stats = {}

    def update(self, rows, coordinates):
        """rows are zero-based indices into src, not candidate IDs. Include key A."""
        rows = np.asarray(rows)
        _require(
            rows.ndim == 1
            and rows.size
            and rows.dtype.kind in "iu"
            and rows.min() >= 0
            and rows.max() < self.seen.size,
            "Bad source rows",
        )
        _require(
            np.unique(rows).size == rows.size and not self.seen[rows].any(),
            "Repeated source rows",
        )
        names = tuple(k for k in coordinates if k != "A")
        _require(
            "A" in coordinates and names and "B" not in names,
            "Supply A plus only C-frame routes",
        )
        _require(
            not self.stats or set(names) == set(self.stats), "Inconsistent route list"
        )
        dims = (len(rows), *LATTICE)
        _require(
            all(np.shape(q) == dims for q in coordinates.values()),
            "Unexpected patch shape",
        )
        expected = self.offsets @ self.frame[rows] + self.origin[rows, None]
        _require(
            np.allclose(coordinates["A"], expected.reshape(dims), atol=5e-8, rtol=0),
            "A lattice or row order changed",
        )
        for k in names:
            values = patch_metrics(coordinates[k])
            if k not in self.stats:
                self.stats[k] = {
                    t: np.empty(self.seen.size, dtype=a.dtype)
                    for t, a in values.items()
                }
            for t, a in values.items():
                self.stats[k][t][rows] = a
        self.seen[rows] = True

    def summary(self):
        """JSON-safe pooled and per-mesh reports. Site medians require complete support."""
        _require(self.seen.all(), "Incomplete geometry audit")
        report = {
            "site_ids_sha256": LOCK,
            "sites": int(self.seen.size),
            "interior_points_per_site": INTERIOR,
            "A_pitch_um": A_UM,
            "C_pitch_um": C_UM,
            "source_u_cross_v_matches_n": True,
            "routes": {},
        }
        for k, values in self.stats.items():
            per_mesh = []
            for i in range(6):
                part = {key: a[self.mesh == i] for key, a in values.items()}
                per_mesh.append(_summarize(part))
            report["routes"][k] = {"all": _summarize(values), "per_mesh": per_mesh}
        return report
