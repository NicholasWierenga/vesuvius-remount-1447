"""Synthetic adapter agreement and validity checks. No production fit or scan access."""

import hashlib
import os

import numpy as np
import pytest
from check_points import inspect
from native_scrollread import load_native
from run_comparison import one_check
from scrollread_oracle import load_oracle
from surface_replay import differences, inside


@pytest.fixture
def pair(tmp_path):
    checkout = os.getenv("SCROLLREAD_GIT")
    if not checkout:
        pytest.skip("Set SCROLLREAD_GIT to the pinned local source")
    path = tmp_path / "synthetic.npz"
    rng = np.random.default_rng(1905)
    p = rng.integers(0, 11, (64, 3)).astype(float) * 256
    p = np.unique(p, axis=0) + 640
    np.savez_compressed(
        path,
        matrix=np.eye(3),
        shift=np.array([0.0, 0.0, -127.0]),
        apart=256,
        places=p,
        moves=rng.standard_normal(p.shape),
    )
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return load_native(checkout, path, expected_sha256=sha), load_oracle(
        path, expected_sha256=sha
    )


def test_numeric_agreement(pair):
    a, b = pair
    x = np.random.default_rng(79).uniform(0.0, 4150.0, size=(92, 7, 3))
    r = one_check(a, b, x)
    assert r["points"] == 644 and r["outside_lattice"] > 0 and r["max_abs_error"] < 1e-5


def test_masked_sources_are_never_warped(pair):
    model = pair[0]
    p = np.array(
        [
            [0.0, 100.0, 100.0],
            [10.0, 200.0, 200.0],
            [8343.0, 0.0, 0.0],
            [1.0, np.nan, 1.0],
            [-1.0, -1.0, -1.0],
            [600.0, 500.0, 500.0],
        ]
    )
    out = inspect(model, p, np.arange(6) != 1)
    np.testing.assert_array_equal(out["source_valid"], [1, 0, 0, 0, 0, 1])
    assert out["xyz"][0, 0] < 0 and not out["target_in_bounds"][0]
    assert out["outside_lattice"][0] and out["target_in_bounds"][-1]
    assert np.isnan(out["xyz"][1:5]).all()


def test_closed_bounds_and_transitions():
    assert inside(np.array([[8731.0, 8731.0, 23877.0], [8731.1, 0, 0]])).tolist() == [
        True,
        False,
    ]
    errors = {
        k: np.array([0.5, 0.51, 0.5])
        for k in (
            "scrollphase",
            "harmos_remount",
            "harmos_refit",
            "average",
            "relink",
            "ck",
        )
    }
    errors["scrollread"] = np.array([0.51, 0.5, 0.5])
    r = differences(errors, np.ones(3, bool))["pairs"]["scrollphase"]
    assert (r["wins"], r["ties"], r["losses"], r["new_above_half"], r["cleared"]) == (
        1,
        1,
        1,
        1,
        1,
    )
