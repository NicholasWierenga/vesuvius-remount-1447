"""Synthetic positive profiles, mask boundaries and cube influence checks."""
import json
import numpy as np
import pytest

from .check import project, score
from .texture import measure
from .leverage import leverage, main


def bundle(centers=(-7., 0., 7.), offset=0.):
    u, v = np.meshgrid([-2., 0., 2.], [-2., 0., 2.])
    n = np.arange(-16, 17)[:, None] * .5
    # Nonlinear example from survey depth to fine level-two z.
    z = n * 9.366 / 9.612 + .002*n*n + .005*(u*u + v*v).ravel()
    f0 = np.stack((u.ravel() + .01*v.ravel()*n, v.ravel() - .01*u.ravel()*n, z), -1)*4 + 1.5
    depth = np.broadcast_to(n, (33, 9))
    lag = np.arange(-24, 25)[:, None, None] * .5

    def peaks(x):
        distance = np.min(np.abs(x[..., None] - centers), -1)
        return 25 + 85*np.exp(-.5*(distance/.85)**2)

    return peaks(depth), peaks(lag+z-offset), f0


@pytest.mark.parametrize("shift,expected", [
    (0, "stable"), (1, "stable"), (-1, "stable"), (3.5, "ambiguous"),
    (7, "switch"), (-7, "switch"), (10, "crossed"), (10.5, "projection_outside")
])
def test_signed_displacement_and_boundary(shift, expected):
    d, f, f0 = bundle()
    normal = np.array([0., 0., 1.])
    lag, tangent = project(f0, f0 + 4*shift*normal, normal)
    result = score(d, f, lag, tangent)
    assert result["status"] == expected
    assert result["reference_supported"] and result["bracketed_rays"] == 9
    if expected in ("switch", "crossed"):
        assert result["side"] == np.sign(shift)
    json.dumps(result, allow_nan=False)


def test_missing_weak_and_one_sided():
    d, f, _ = bundle((0.,))
    assert score(d, f)["status"] == "no_coherent_rival"
    d, f, _ = bundle((0., 7.))
    assert score(d, f, 7.)["bracketed_rays"] == 0
    assert score(d*0, f)["status"] == "weak_source"
    assert score(d, f*0)["status"] == "weak_target"
    assert score(d, f, 0., 1.1)["status"] == "projection_off_axis"
    f[0, 0, 0] = np.nan
    assert score(d, f)["status"] == "missing_support"


def test_repeated_peak_and_disagreement():
    # A whole-period baseline error on an identical stack evades this warning.
    d, f, _ = bundle(np.arange(-35., 36., 7.), offset=7.)
    assert score(d, f, 0.)["status"] == "stable"
    shift = np.full((33, 9), 7.)
    shift[:, :3] = -7.
    assert score(d, f, shift)["status"] == "ambiguous"
    shift[:, 2] = 7.
    assert score(d, f, shift)["status"] == "switch"


def test_mask_boundary_can_remain_after_interpolation():
    # Every interpolated sample is positive. One contributing input voxel is
    # zero on the left half, leaving a shared intensity step on flat tissue.
    left = np.full((9, 17, 17), 100.)
    right = left.copy()
    right[..., :8] = 0.
    interpolated = .5*left + .5*right
    result = measure(interpolated, interpolated)
    assert result["status"] == "ok" and result["r"] == pytest.approx(1.)
    assert (interpolated > 0).all() and not (right > 0).all()


def fixture():
    rows = []
    for g in ("A", "B", "C"):
        for cube in (1, 2):
            candidate = .3 if g == "A" and cube == 1 else 0.
            methods = {}
            for key, value in (("official", 0.), ("atlas", .1), ("candidate", candidate)):
                methods[key] = dict(texture=dict(status="ok", r=value, raw=-value),
                                    positive_texture=True)
            rows.append(dict(id=f"{g}{cube}", segment=g, cube=[cube, 0, 0],
                             d_texture_positive=True, methods=methods))
    return {"rows": rows}


def test_cube_drops_are_joint_across_segments():
    d = fixture()
    # Duplicate an entire grid to make the pooled and equal-grid means differ.
    d["rows"] += [dict(r, id="more"+r["id"]) for r in d["rows"] if r["segment"] == "A"]
    result = leverage(d)
    assert result["complete_omissions"] == 2 and result["largest_cube_sites"] == 4
    vs = result["candidate_minus"]["official"]
    assert vs["full"] == pytest.approx(.05)
    assert vs["minimum_after_omission"] == pytest.approx(0.)
    assert vs["maximum_after_omission"] == pytest.approx(.1)
    assert leverage(d, raw=True)["candidate_minus"]["official"]["full"] == pytest.approx(-.05)


def test_strict_support_and_incomplete_omissions():
    d = fixture()
    d["rows"][0]["methods"]["atlas"]["positive_texture"] = False
    assert leverage(d)["paired"] == 6
    strict = leverage(d, strict=True)
    assert strict["paired"] == 5 and strict["incomplete_omissions"] == 1
    d["rows"][1]["methods"]["candidate"]["texture"]["status"] = "nonpositive"
    with pytest.raises(ValueError, match="No shared"):
        leverage(d, strict=True)
    d["rows"].append(d["rows"][1])
    with pytest.raises(ValueError, match="Duplicate"):
        leverage(d)


def test_cli_does_not_print_identifiers(tmp_path, monkeypatch, capsys):
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(fixture()), encoding="utf8")
    monkeypatch.setattr("sys.argv", ["leverage", str(path)])
    main()
    payload = capsys.readouterr().out
    assert "A1" not in payload and "rows.json" not in payload
    assert json.loads(payload)["paired"] == 6

