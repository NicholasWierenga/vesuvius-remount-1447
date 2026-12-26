"""Standalone synthetic negative controls for the frozen profile and tap checks.

Run python -m profiles.adhoc_positive_qa from the surface benchmark root. CSV goes to stdout.
No input files, fitted transform, real imagery or outcome data are used.
"""
import csv
import sys
import numpy as np

from .positive import all_positive, tap_status, NONPOSITIVE
from .profile_check import CENTER, D_UM, F2_UM, center_score, grids, sample, score

SIDE = 64
MID = np.full(3, (SIDE - 1) / 2)
RATIO = D_UM / F2_UM


def synthetic_map(d_xyz):
    """Map physical positions on two parallel synthetic grids into F0 XYZ."""
    return 4 * (MID + (d_xyz - MID) * RATIO) + 1.5


def cube(values):
    """Broadcast a depth trace to a native uint8 ZYX volume."""
    z = np.rint(np.broadcast_to(values, (SIDE,))).astype(np.uint8)
    return np.broadcast_to(z[:, None, None], (SIDE,)*3).copy()


def ridge(z, period):
    wrapped = (z + period / 2) % period - period / 2
    return np.exp(-.5 * (wrapped / 1.1)**2)


def phantoms():
    z = np.arange(SIDE) - MID[2]
    edge, slab = z > 0, np.abs(z) < 3
    yield "zero_edge", cube(120*edge), cube(155*edge)
    yield "zero_slab", cube(120*slab), cube(155*slab)
    yield "uniform_positive", cube(120), cube(155)
    yield "all_zero", cube(0), cube(0)
    # A nonzero background passes the zero-tap test despite the same boundary.
    yield "positive_edge", cube(8+112*edge), cube(8+147*edge)
    for period in (8, 20):
        # The designated source and target ridges differ by a whole period.
        # The sampled target image cannot distinguish a copy from its neighbor.
        d = cube(80+65*ridge(z*RATIO, period))
        f = cube(105+40*ridge(z-period, period))
        assert np.array_equal(f, cube(105+40*ridge(z, period)))
        yield f"hop_{period}", d, f


def evaluate(name, a, b, d, f):
    x = sample(a, d)
    y = sample(b, f)
    fixed = center_score(x, y[CENTER])
    result = score(x, y)
    assert fixed["center_status"] == result["center_status"]
    assert fixed["center_r"] == result["center_r"]
    pairs = ((a, d), (b, f[CENTER]), (b, f))
    counts = []
    supported = []
    for volume, points in pairs:
        codes = tap_status(volume, points)
        assert np.all((codes==0) | (codes==NONPOSITIVE))
        counts.append(int(np.count_nonzero(codes==NONPOSITIVE)))
        supported.append(all_positive(volume, points))
        assert supported[-1] == (counts[-1] == 0)
    center_ok = supported[0] and supported[1]
    search_ok = center_ok and supported[2]
    return dict(case=name, original_center=result["center_status"], r=result["center_r"],
                original_lag=result["status"], lag_f2=result["lag_f2"], gap=result["gap"],
                rays=result["agreeing_rays"], failed_D=counts[0], failed_F_center=counts[1],
                failed_F_search=counts[2], positive_center=center_ok, positive_search=search_ok,
                strict_center=result["center_status"] if center_ok else "support",
                strict_lag=result["status"] if search_ok else "support")


def controls():
    d, f, axis = grids(MID, *np.eye(3), synthetic_map)
    assert d.shape == (33,9,3) and f.shape == (49,33,9,3)
    np.testing.assert_array_equal(axis, [0.,0.,1.])
    rows={name:evaluate(name,a,b,d,f) for name,a,b in phantoms()}
    for k in ("zero_edge","zero_slab"):
        r=rows[k]
        assert r["original_center"] == r["original_lag"] == "ok"
        assert r["r"] > .99 and abs(r["lag_f2"]) < .05
        assert r["strict_center"] == r["strict_lag"] == "support"
        assert min(r["failed_D"],r["failed_F_center"],r["failed_F_search"]) > 0
    for k in ("uniform_positive","all_zero"):
        assert rows[k]["original_center"] == rows[k]["original_lag"] == "source_contrast"
    assert rows["uniform_positive"]["strict_center"] == "source_contrast"
    assert rows["all_zero"]["strict_center"] == "support"
    assert rows["positive_edge"]["strict_lag"] == "ok"
    assert rows["hop_8"]["positive_search"] and rows["hop_8"]["strict_lag"] == "ambiguous"
    assert rows["hop_20"]["strict_lag"] == "ok" and abs(rows["hop_20"]["lag_f2"]) < .05
    return list(rows.values())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Remove -O to retain synthetic checks")
    results=controls()
    writer=csv.DictWriter(sys.stdout,fieldnames=list(results[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
