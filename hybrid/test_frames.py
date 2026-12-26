"""Offline L0 frame tests. Set PHERC1447_CACHE for the optional pinned control."""

import os
from pathlib import Path

import numpy as np
import pytest
from scrollphase.mesh import transfer_points

from hybrid import A, B, C, Hybrid, load


class _Point:
    step = np.array([0.25, 0.5, 1.0])

    def to_new(self, p, part, normal):
        assert part == "point" and normal is None
        return p + self.step

    def to_old(self, p, part, normal):
        assert part == "point" and normal is None
        return p - self.step


class _Sharp:
    old_id, new_id = B, C

    def old_to_new(self, p, *, corrected=True):
        assert corrected
        return p[:, [1, 0, 2]] - [0, 0, 1000]

    def new_to_old(self, p, *, corrected=True):
        assert corrected
        return p[:, [1, 0, 2]] + [0, 0, 1000]


@pytest.fixture
def route():
    route = Hybrid.__new__(Hybrid)
    route._h, route._sharp = _Point(), _Sharp()
    return route


def test_ids_pitches_and_noncommuting_steps(route):
    assert (A, B, C) == ("20250521151220", "20261223155235", "20261223111419")
    assert (route.old_id, route.new_id) == (A, C)
    assert (route.old_shape, route.new_shape) == ((24297, 8343, 8343), (23878, 8732, 8732))
    assert (route.old_um, route.new_um) == (8.64, 8.139)
    assert route.scale_ratio == pytest.approx(8.139 / 8.64)
    # A's last valid Z maps to 24297 in B, which has one more plane.
    a = np.array([[1000.25, 2500.0, 24296.0], [3555.0, 3888.25, 6205.0]])
    c = np.array([[2500.5, 1000.5, 23297.0], [3888.75, 3555.25, 5206.0]])
    np.testing.assert_allclose(transfer_points(route, a, source_id=A), c, rtol=0, atol=1e-9)
    np.testing.assert_allclose(transfer_points(route, c, source_id=C), a, rtol=0, atol=1e-9)
    with pytest.raises(ValueError):
        transfer_points(route, a, source_id=B)


@pytest.mark.parametrize(
    "src,xyz",
    [
        (A, [11, 25, 24297]),  # Out of A but in B
        (A, [8342, 25, 9000]),  # In A and would fit C, but intermediate X exceeds B
        (A, [11, 25, 998.5]),  # Valid A and B, negative C Z
        (C, [11, 25, 23878]),  # Out of C
        (C, [11, 25, 23298]),  # In C but intermediate Z exceeds B
        (C, [0, 25, 7000]),  # Valid C and B, negative A Y
    ],
)
def test_no_clipping_at_any_frame(route, src, xyz):
    with pytest.raises(ValueError):
        transfer_points(route, np.array([xyz], float), source_id=src)


def test_frozen_route_on_synthetic_points():
    cache = os.environ.get("PHERC1447_CACHE")
    if not cache or not (Path(cache) / "harm1447.json").is_file():
        pytest.skip("Optional pinned HARMOS cache unavailable")
    # Computed with the point branch from texture-study and full B-to-C field.
    # Reversing HARMOS still lands in bounds for every one of these inputs.
    a = np.array(
        [
            [1899.375, 4618.125, 2389.625],
            [5214.75, 3170.25, 11156.625],
            [2891.5, 6590.375, 21509.875],
            [3555.125, 3888.375, 6205.625],
        ]
    )
    c = np.array(
        [
            [6902.351500464062, 4295.1710714543005, 1399.8784664126072],
            [3423.2305996600653, 5826.043312726371, 10727.012369608836],
            [5868.342831719247, 2162.547015602656, 21720.134454240302],
            [5164.376729491256, 5066.779063861924, 5460.292083829883],
        ]
    )
    route = load(Path(cache))
    np.testing.assert_allclose(route.old_to_new(a), c, rtol=0, atol=1e-7)
    np.testing.assert_allclose(route.new_to_old(c), a, rtol=0, atol=2e-5)


def test_inverse_rejects_achieved_cycle_discrepancy(route):
    # Both inverse outputs are finite and in range. One misses its forward
    # check, so no part of the mixed batch can be returned.
    original = route._h.to_old

    def off_by_one(p, part, normal):
        out = original(p, part, normal)
        out[-1, 0] += 1.0
        return out

    route._h.to_old = off_by_one
    with pytest.raises(ValueError, match="[Ii]nverse"):
        route.new_to_old([[1500.0, 2100.0, 4200.0], [2700.0, 3500.0, 8100.0]])
