"""Offline control checks on synthetic points. No model or source data required."""
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from . import proximity as prox
from . import taper


def test_artificial_radius_and_invalid_inputs():
    prox._self_check()


@pytest.fixture
def maps(monkeypatch):
    def fake():
        # The moving XYZ are F0 and map to 0 and 900 in F2.
        return {
            "official": prox._trees(dict(fixed_landmarks=[[0]*3], moving_landmarks=[[1.5]*3]), 1),
            "atlas": prox._trees(dict(fixed_landmarks=[[500]*3], moving_landmarks=[[3601.5]*3]), 1),
        }
    monkeypatch.setattr(prox, "_published", fake)


def test_each_map_minimum_and_overlap(maps):
    d = [[160,160,160], [200]*3, [500]*3, [300]*3]
    f = [[500]*3, [740]*3, [1]*3, [400]*3]
    np.testing.assert_array_equal(prox.gaps(d, f), [160, 160, 0, 200])
    by = prox.gaps_by_map(d, f)
    np.testing.assert_array_equal(by["official"], [160, 200, 1, 300])
    np.testing.assert_array_equal(by["atlas"], [340, 160, 0, 200])
    assert taper.proximity_counts(**by) == dict(n=4, official=2, atlas=2, both=1, either=3, neither=1)


def test_finite_domain_and_unchanged_zero_support():
    data = taper.describe([1., 1.-1e-14, .75, 0.], [1., 2., 3., 0.])
    assert (data["plateau"], data["partial"], data["zero"]) == (2,1,1)
    assert data["movement_um_median"] == pytest.approx(1.5)
    for w, m in (([0.],[1.]), ([1.1],[0.]), ([-1.],[0.]), ([np.nan],[0.]),
                 ([1.],[np.inf]), ([.5],[]), ([],[])):
        with pytest.raises(ValueError):
            taper.describe(w, m)


def test_statuses_on_same_site_only():
    sites = [dict(id=k, segment="s", d_xyz=[0,0,k]) for k in (1,2,3)]
    rows = [dict(s, methods={name: dict(texture={"status":"ok"})
                            for name in ("official","atlas","candidate")}) for s in reversed(sites)]
    rows[0]["methods"]["atlas"]["texture"]["status"] = "masked"
    np.testing.assert_array_equal(taper.site_mask(sites,rows), [True,True,False])
    with pytest.raises(ValueError):
        taper.site_mask(sites,rows+[rows[0]])
    rows[1]["d_xyz"] = [0,0,99]
    with pytest.raises(ValueError):
        taper.site_mask(sites,rows)


def test_canonical_site_key_and_raw_source_digest(monkeypatch):
    row = dict(id="k", segment="s", row=2, column=7, D=[1,2,3], F=[4,5,6])
    keys = [["k","s",2,7,[1,2,3],[4,5,6]]]
    digest = sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(taper, "SITE_KEY_SHA", digest)
    blob = json.dumps({"sites":[row]}).encode()
    for pin in (digest, sha256(blob).hexdigest()):
        assert taper.checked_sites(blob, {"sites":pin}) == [row]
    with pytest.raises(ValueError):
        taper.checked_sites(blob, {"sites":"unmatched"})
    changed = json.dumps({"sites":[dict(row, row=3)]}).encode()
    with pytest.raises(ValueError):
        taper.checked_sites(changed, {"sites":sha256(changed).hexdigest()})


def test_aggregate_only_and_frozen_counts():
    from pathlib import Path
    table = json.loads(Path(__file__).with_name("diagnostics.json").read_text())
    assert table["support"]["all_survey_vertices"]["n"] == 108731
    assert table["support"]["all_survey_vertices"]["zero"] == 0
    assert table["proximity"]["selected"]["either"] == 36
    assert table["proximity"]["selected"]["neither"] == 61
    assert table["proximity"]["common"]["neither"] == 60
    for r in table["support"].values():
        assert all(isinstance(v, (int,float)) for v in r.values())
        assert r["n"] == r["plateau"] + r["zero"] + r["partial"]
    for r in table["proximity"].values():
        assert all(isinstance(v, int) for v in r.values())
        assert r["n"] == r["either"]+r["neither"]
        assert r["either"] == r["official"]+r["atlas"]-r["both"]


def test_geometry_only_off_grid_centers_are_counted_separately():
    pair = SimpleNamespace(d_valid=np.array([[True,False],[True,True]]),
                           support=np.array([[True,False],[True,False]]),
                           d0=np.arange(12).reshape(2,2,3), f2=np.zeros((2,2,3)))
    grid = SimpleNamespace(SEGMENTS=["s"],load_pair=lambda name, cache:pair)
    site = dict(id="k",segment="s",row=1,column=0,d_xyz=[6,7,8])
    d, f, eligible, selected = taper.geometry(grid, None, [site])
    assert d.shape == f.shape == (3,3)
    np.testing.assert_array_equal(eligible,[True,True,False])
    np.testing.assert_array_equal(selected,[1])
    with pytest.raises(ValueError):
        taper.geometry(grid, None, [dict(site,column=1,d_xyz=[9,10,11])])
    with pytest.raises(ValueError):
        taper.geometry(grid, None, [site,dict(site,id="second")])


def test_units_and_count_denominators(maps):
    d = np.array([[160]*3, [200]*3, [500]*3, [300]*3], float)
    f = np.array([[500]*3, [740]*3, [1]*3, [400]*3], float)
    weights = np.array([1., .25, 0., 1.])
    model = SimpleNamespace(support=lambda x:weights,
                            forward=lambda x:x+weights[:,None]*np.array([3.,4.,0.]))
    report = taper.summarize(model,lambda x:x,d,f,np.array([1,1,0,1], bool),
                             np.array([0,3]),np.array([False,True]))
    group = report["support"]
    assert [group[k]["n"] for k in ("all_survey_vertices","joint_centers","selected","common")] == [4,3,2,1]
    assert group["common"]["movement_um_median"] == pytest.approx(5*2.403)
    assert report["proximity"]["common"]["neither"] == 1
    json.dumps(report, allow_nan=False)
