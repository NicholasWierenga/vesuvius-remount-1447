"""Synthetic analytic and numerical checks without calibration, CT or model inputs."""

import hashlib

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist

if __package__:
    from .scrollread_oracle import Oracle, compare_xyz, load_oracle
else:
    from scrollread_oracle import Oracle, compare_xyz, load_oracle


M = np.array([[1.01, 0.03, -0.01], [-0.02, 0.98, 0.002], [0.001, -0.001, 1.05]])
T = np.array([13.0, -7.0, 5.0])


def test_affine_order_and_mask():
    m = Oracle(M, T)
    zyx = np.array([[[2.0, 13.0, 7.0], [4.0, 8.0, 1.0]]])
    truth = np.stack([M @ q + T for q in zyx[0]])[None]
    np.testing.assert_allclose(m(zyx), truth)
    np.testing.assert_allclose(m.forward_xyz(zyx[..., ::-1]), truth[..., ::-1])
    masked = zyx.copy()
    masked[0, 0] = np.nan
    with pytest.raises(ValueError):
        m(masked)
    y = m(masked, valid=np.array([[False, True]]))
    assert np.isnan(y[0, 0]).all()
    np.testing.assert_allclose(y[0, 1], truth[0, 1])
    np.testing.assert_array_equal(m.flags(masked), [[8, 0]])
    with pytest.raises(ValueError):
        m(zyx, valid=np.array([True, False]))
    with pytest.raises(ValueError):
        m(zyx, valid=np.array([[1, 0]]))
    with pytest.raises(ValueError):
        m([-1, 2, 3])
    assert m(np.empty((0, 3))).shape == (0, 3)


def test_two_nodes_analytically():
    # For sites distance L apart, lambda_0 = 1/2 + (r_1-r_0)/(2*(L+5)).
    positions = np.array([[16, 16, 16], [32, 16, 16]], float)
    moves = np.array([[5, 0, 1], [0, 7, 1]], float)
    m = Oracle(np.eye(3), np.zeros(3), 8, positions, moves)
    np.testing.assert_array_equal(m.low, [8, 8, 8])
    np.testing.assert_array_equal(m.shape, [5, 3, 3])
    points = np.array([[16, 16, 16], [20, 16, 16], [24, 16, 16], [32, 16, 16]], float)
    weight = 0.5 + (48 - 2 * points[:, 0]) / (2 * 21)
    truth = points + weight[:, None] * moves[0] + (1 - weight[:, None]) * moves[1]
    np.testing.assert_allclose(m(points), truth, atol=5e-7, rtol=0)


def test_zero_fill_cutoff_and_nearest_edge():
    # At the middle lattice vertex each observation is exactly six pitches away.
    positions = np.array([[10, 10, 10], [34, 10, 10]], float)
    moves = np.tile([3, 4, 5], (2, 1))
    m = Oracle(np.eye(3), np.zeros(3), 2, positions, moves)
    q = np.array([[22, 10, 10], [21, 10, 10], [20, 10, 10], [36, 10, 10], [54, 10, 10]])
    np.testing.assert_allclose(
        m(q) - q, np.array([[0, 0, 0], [1.5, 2, 2.5], [3, 4, 5], [3, 4, 5], [3, 4, 5]])
    )
    np.testing.assert_array_equal(m.flags(q), [6, 2, 0, 0, 1])
    assert m.systems()["at_cutoff"] >= 1
    # No clipping of the affine coordinate at physical CT boundaries.
    same = Oracle(np.eye(3), np.zeros(3))
    sites = [[8342, 8342, 23877], [8343, 0, 0], [0, 0, 23878], [0, 0, 24296], [0, 0, 24297]]
    masks = same.diagnostics_xyz(sites)
    np.testing.assert_array_equal(masks["source_in_bounds"], [1, 0, 1, 1, 0])
    np.testing.assert_array_equal(masks["target_in_bounds"], [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(masks["valid"], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(same.forward_xyz(sites), sites)


def test_neighborhood_ties_are_counted():
    p = np.repeat([[7.0, 9.0, 10.0]], 41, axis=0)
    u = np.tile([0.25, 0.5, 1], (41, 1))
    m = Oracle(M, T, 4, p, u)
    np.testing.assert_allclose(m(p), p @ M.T + T + u)
    assert m.systems()["neighbor_ties"] > 0


def test_nonlinear_pinned_archive(tmp_path):
    # Compare the dual oracle with a dense primal calculation on an irregular
    # cloud. The reference uses complete distance sorting and a regular-grid
    # interpolator, not the oracle's tree or its tensor-product weight routine.
    rng = np.random.default_rng(144721)
    points = rng.uniform([12, 14, 15], [49, 61, 46], (57, 3))
    moves = rng.standard_normal((57, 3)) * [1.7, 2.5, 1.3]
    f = tmp_path / "synthetic.npz"
    np.savez(f, matrix=M, shift=T, apart=12, places=points, moves=moves)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        load_oracle(f, expected_sha256="0" * 64)
    oracle = load_oracle(f, expected_sha256=sha)
    axis = [np.arange(lo - 12, hi + 24, 12) for lo, hi in zip(points.min(0), points.max(0))]
    lattice = np.empty(tuple(map(len, axis)) + (3,), dtype=np.float32)
    for index in np.ndindex(lattice.shape[:-1]):
        x = np.array([a[k] for a, k in zip(axis, index)])
        dist = np.linalg.norm(points - x, axis=1)
        ids = np.argsort(dist)[:40]
        a = points[ids]
        h = 5 * np.eye(40) - cdist(a, a)
        mat = np.block([[h, np.ones((40, 1))], [np.ones((1, 40)), np.zeros((1, 1))]])
        coef = np.linalg.solve(mat, np.vstack((moves[ids], np.zeros(3))))
        lattice[index] = np.r_[-dist[ids], 1.0] @ coef
    interpolate = RegularGridInterpolator(axis, lattice)
    low, high = np.array([(a[0], a[-1]) for a in axis]).T

    class Dense:
        def forward_xyz(self, xyz):
            zyx = xyz[:, ::-1]
            delta = interpolate(zyx.clip(low, high)).astype("f")
            return (zyx @ M.T + T + delta)[:, ::-1]

    q = rng.uniform(0, 95, (9, 19, 3))
    audit = compare_xyz(Dense(), oracle, q)
    assert audit["points"] == 171 and audit["max_abs_error"] < 1e-5
    assert audit["outside_lattice"] > 0
    solved = oracle.systems().copy()
    compare_xyz(Dense(), oracle, q)
    assert solved == oracle.systems()


def test_fails_closed_without_relative_tolerance():
    exact = Oracle(np.eye(3), np.zeros(3))
    with pytest.raises(ArithmeticError):
        compare_xyz(Oracle(np.eye(3), [0, 0, 2e-5]), exact, [[8000, 6000, 15000]])
    with pytest.raises(ArithmeticError):
        compare_xyz(Oracle(np.eye(3), [-1e-8, 0, 0]), exact, [[0, 0, 0]])
    with pytest.raises(ValueError):
        compare_xyz(exact, exact, np.empty((0, 3)))
