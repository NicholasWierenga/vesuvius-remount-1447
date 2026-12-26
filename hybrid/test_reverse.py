"""Regression cases for strict point inversion and row attribution."""

import csv
import os
from pathlib import Path

import numpy as np
import pytest

import hybrid
from hybrid.__main__ import main
from hybrid.reverse import TOL, Refusal, _sharp_back


@pytest.fixture
def pinned():
    cache = Path(os.environ.get("PHERC1447_CACHE", "data"))
    if not (cache / "harm1447.json").is_file():
        pytest.skip("Set PHERC1447_CACHE for fixed calibration tests")
    return hybrid.load(cache)


def test_w060_underconvergence(pinned):
    # Public 20260928183144-w060 vertex [83,308]. The stored C grid is float32.
    a = np.array([[4169.60009765625, 4171.1259765625, 12196.0244140625]])
    c = pinned.old_to_new(a).astype("f4").astype(float)
    b = pinned._sharp.new_to_old(c)
    a4 = pinned._h.to_old(b, "point", None)
    assert abs(pinned.old_to_new(a4) - c).max() > TOL
    recovered = pinned.new_to_old(c)
    b2, c2 = pinned.stages(recovered)
    assert np.max(abs(b2 - b)) <= TOL and np.max(abs(c2 - c)) <= TOL
    assert np.linalg.norm(recovered - a) < 0.001


def test_two_preimages_refused(pinned):
    # Distinct synthetic sources whose forward maps agree at numerical precision.
    a = np.array(
        [
            [4171.004829629132, 4170.998705904774, 19524.636363636364],
            [4170.838903484676, 4170.81913146455, 19524.870827851497],
        ]
    )
    b, c = pinned.stages(a)
    assert np.linalg.norm(a[0] - a[1]) > 0.33
    assert abs(b[0] - b[1]).max() < 1e-8 and abs(c[0] - c[1]).max() < 1e-8
    for row in (c[:1], c[1:], c[::-1]):
        with pytest.raises(Refusal, match="NEAR_AXIS"):
            pinned.new_to_old(row)


def test_batch_stopping_and_edge(pinned):
    good = [2730.8636044837313, 3790.9832593590345, 11296.659110869889]
    cases = [
        ([126.16826243536343, 8091.032242173285, 10345.498329482707], "A_BOUNDS"),
        ([8731.0, 8731.0, 23877.0], "C_BOUNDS"),
    ]
    for bad, code in cases:
        for seq, i in (([bad], 0), ([good, bad], 1), ([bad, good], 0), ([bad, bad], 0)):
            with pytest.raises(Refusal) as err:
                pinned.new_to_old(seq)
            assert (err.value.index, err.value.code) == (i, code)
    points = np.array([good, cases[0][0]])
    one = np.vstack([pinned._sharp.new_to_old(row[None]) for row in points])
    np.testing.assert_allclose(_sharp_back(pinned._sharp, points), one, atol=1e-10, rtol=0)


def test_late_bad_record_rejects_entire_batch(monkeypatch, tmp_path, capsys):
    class Identity:
        def to_old(self, p, *args):
            return p

        def to_new(self, p, *args):
            return p

        def new_to_old(self, p, **kw):
            return p

        def old_to_new(self, p, **kw):
            return p

        old_id, new_id, recon = hybrid.B, hybrid.C, None

    route = hybrid.Hybrid(Identity(), Identity())
    monkeypatch.setattr("hybrid.__main__.load", lambda cache: route)
    src, dst = tmp_path / "input.csv", tmp_path / "output.csv"
    with src.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "x", "y", "z"])
        w.writerows([["Private,test\nline", 2111, 2222, 9000]] * 8192)
        w.writerow(["Private", 4171, 4171, 10000])
    with pytest.raises(SystemExit) as err:
        main(["points", str(src), str(dst), "--source-id", hybrid.C])
    result = capsys.readouterr()
    assert "NEAR_AXIS index=8192 csv_record=8194" in result.err
    assert not any(term in result.err for term in ("4171", "Private", str(src)))
    assert err.value.code == 2 and not result.out and not dst.exists()
