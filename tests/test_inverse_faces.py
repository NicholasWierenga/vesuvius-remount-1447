"""Checked point reversal at the native array faces, no image or network access.

These are numerical checks on extrapolated coordinates, outside calibrated tissue.
"""

import csv

import numpy as np
import pytest

from scrollphase.mesh import transfer_points
from scrollphase.model import load_model
from scrollphase.transfer import transfer_csv


@pytest.fixture(params=["PHerc1447", "PHerc1447-sharp"])
def model(request):
    return load_model(request.param)


def edge_rows():
    return np.array(
        [
            [8342.0, 4171.0, 10500.0],
            [4171.0, 8342.0, 10500.0],
            [8342.0, 596.0, 22561.0],
            [8342.0, 1788.0, 12148.0],
            [8342.0, 4512.375, 12917.8125],
            [6222.375, 8342.0, 9531.25],
        ]
    )


def test_recover_unchanged_forward_coordinates_individually_and_together(model):
    p = np.vstack((edge_rows(), [2816.0, 1200.0, 19083.0]))
    q = transfer_points(model, p, source_id=model.old_id)
    original = q.copy()
    for order in (np.arange(len(q)), np.arange(len(q))[::-1]):
        back = transfer_points(model, q[order], source_id=model.new_id)
        np.testing.assert_allclose(back, p[order], atol=1e-4, rtol=0)
    for i in range(len(q)):
        back = transfer_points(model, q[i : i + 1], source_id=model.new_id)
        np.testing.assert_allclose(back[0], p[i], atol=1e-4, rtol=0)
    np.testing.assert_array_equal(q, original)


def test_chunk_boundary_and_untouched_interior(model):
    rng = np.random.default_rng(1447)
    p = rng.uniform([1700.0, 1700.0, 2200.0], [6500.0, 6500.0, 22000.0], (8205, 3))
    indices = [0, 1, 8190, 8191, 8192, 8204]
    p[indices] = edge_rows()
    q = transfer_points(model, p, source_id=model.old_id)
    np.testing.assert_array_equal(
        q, np.vstack([model.old_to_new(q0) for q0 in (p[:8192], p[8192:])])
    )
    direct = np.vstack([model.new_to_old(q0) for q0 in (q[:8192], q[8192:])])
    checked = transfer_points(model, q, source_id=model.new_id)
    untouched = np.ones(len(p), bool)
    untouched[indices] = False
    np.testing.assert_array_equal(checked[untouched], direct[untouched])
    np.testing.assert_allclose(checked, p, rtol=0, atol=1.0e-4)
    touched = np.any(checked != direct, axis=1)
    if touched.any():
        residual = np.linalg.norm(
            model.old_to_new(checked[touched]) - q[touched], axis=1
        )
        assert np.max(residual) <= 1.0e-8


@pytest.mark.parametrize("start_c", [False, True])
def test_strict_source_even_one_float_outside_every_face(model, start_c):
    shape = model.new_shape if start_c else model.old_shape
    source = model.new_id if start_c else model.old_id
    upper = np.array(shape[::-1], float) - 1
    for axis in range(3):
        for value in (
            np.nextafter(0.0, -np.inf),
            np.nextafter(upper[axis], np.inf),
            np.nan,
            np.inf,
            -np.inf,
        ):
            p = np.tile(upper / 2, (3, 1))
            p[1, axis] = value
            with pytest.raises(ValueError, match="source:.*index 1"):
                transfer_points(model, p, source_id=source)


@pytest.mark.parametrize("offset", [1e-7, 5e-5, 1e-3, 1.0])
def test_genuine_outside_inverse_target_rejected(model, offset):
    # Construct a valid C query whose preimage lies beyond an X or Y face.
    # The low-level model can extrapolate. The checked point API cannot.
    for axis in (0, 1):
        p = np.array([[2816.0, 1200.0, 19083.0], [4171.0, 4171.0, 10500.0]])
        p[1, axis] = 8342.0 + offset
        q = model.old_to_new(p)
        assert np.all((q >= 0) & (q <= np.array(model.new_shape[::-1]) - 1))
        with pytest.raises(ValueError, match="target:.*index 1"):
            transfer_points(model, q, source_id=model.new_id)
        with pytest.raises(ValueError, match="target:.*index 0"):
            transfer_points(model, q[1:], source_id=model.new_id)


def test_fractional_points_just_inside_the_face(model):
    # A tiny interior displacement can still have subvoxel interpolation
    # roundoff. Preserve the original solver where no projection is required.
    y_z = np.random.default_rng(1447).uniform(
        [600.0, 1300.0], [8100.0, 23200.0], size=(128, 2)
    )
    p = np.column_stack([np.full(len(y_z), 8342.0 - 1e-5), y_z])
    q = transfer_points(model, p, source_id=model.old_id)
    direct = model.new_to_old(q)
    assert np.all(direct[:, 0] < 8342.0)
    checked = transfer_points(model, q, source_id=model.new_id)
    np.testing.assert_array_equal(checked, direct)


def test_mixed_csv_keeps_every_row_or_writes_nothing(model, tmp_path):
    p = np.vstack((edge_rows(), [2816.0, 1200.0, 19083.0]))
    src, out = tmp_path / "input.csv", tmp_path / "returned.csv"

    def write(points):
        with src.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "x", "y", "z", "volume_id"])
            for i, q in enumerate(model.old_to_new(points)):
                writer.writerow([i, *map(float, q), model.new_id])

    write(p)
    info = transfer_csv(model, src, out, source_id=model.new_id)
    assert info["points"] == len(p)
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["id"]) for r in rows] == list(range(len(p)))
    assert all(r["volume_id"] == model.old_id for r in rows)
    xyz = np.array([[float(r[k]) for k in "xyz"] for r in rows])
    np.testing.assert_allclose(xyz, p, rtol=0, atol=1e-4)
    p[1, 1] += 5e-5
    write(p)
    failed = tmp_path / "target-failed.csv"
    with pytest.raises(ValueError, match="target:"):
        transfer_csv(model, src, failed, source_id=model.new_id)
    assert not failed.exists()
