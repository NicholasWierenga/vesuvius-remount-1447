"""Analytic crop tests and optional offline PHerc. 1447 development checks."""

import os
from pathlib import Path

import numpy as np
import pytest
from scroll1447 import volumes

from hybrid import A, B, C, Hybrid, load
from hybrid.crops import extract


class Ramp:
    side = 4
    level = 0

    def __init__(self, name, missing=None):
        self.name, self.missing = name, missing
        self.shape = Hybrid.old_shape if name == "old" else Hybrid.new_shape

    def read_block(self, idx):
        z, y, x = np.indices((4, 4, 4)) + 4 * np.asarray(idx)[:, None, None, None]
        a = (2 + (x + 2 * y + 3 * z) % 240).astype(np.uint8)
        if self.missing is not None:
            i, j, k = self.missing
            a[(x == i) & (y == j) & (z == k)] = 0
        return a


class First:
    def __init__(self):
        self.calls = 0

    def to_new(self, xyz, part, normal):
        assert part == "point" and normal is None
        self.calls += len(xyz)
        return xyz - [44.5, 0, 40]


class Second:
    old_id, new_id, recon = B, C, None

    def __init__(self):
        self.calls = 0

    def old_to_new(self, xyz, *, corrected=True):
        assert corrected
        self.calls += len(xyz)
        return xyz + [45, 0.25, 40.75]


def test_crop_zyx_taps_and_intermediate_support():
    first, second = First(), Second()
    arrays, info = extract(
        Hybrid(first, second),
        Ramp("old", (302, 400, 2000)),
        Ramp("dec", (307, 404, 2002)),
        (300, 400, 2000),
        (7, 5, 3),
    )
    z, y, x = np.indices((3, 5, 7)) + np.array([2000, 400, 300])[:, None, None, None]
    native = 2 + (x + 2 * y + 3 * z) % 240
    a_ok = ~((x == 302) & (y == 400) & (z == 2000))
    c_ok = ~((x == 306) & (y >= 403) & (z >= 2001))
    # Every sampled position in column 300 has measured A and C signals.
    # Its B coordinate is 255.5, outside the intermediate envelope.
    paired = a_ok & c_ok & (x > 300)
    assert first.calls == second.calls == paired.size
    assert info["center_xyz"] == [303, 402, 2001] and info["center_accepted"]
    assert info["source_id"] == A and info["remount_id"] == C
    assert info["paired_valid"] == int(paired.sum())
    assert info["intermediate_id"] == B
    assert info["intermediate_in_envelope"] == int((x > 300).sum())
    np.testing.assert_array_equal(arrays["intermediate_in_envelope"], x > 300)
    np.testing.assert_array_equal(arrays["source"], np.where(a_ok, native, 0))
    np.testing.assert_allclose(arrays["remount"], np.where(c_ok, native + 3.25, 0))
    for name, expected in (
        ("source_valid", a_ok),
        ("remount_valid", c_ok),
        ("paired_valid", paired),
    ):
        np.testing.assert_array_equal(arrays[name], expected)
    for axis, expected in zip("xyz", (x + 0.5, y + 0.25, z + 0.75)):
        np.testing.assert_array_equal(arrays["remount_" + axis], expected)


def test_intermediate_invalid_center_refuses_even_with_measured_ac():
    with pytest.raises(ValueError):
        extract(Hybrid(First(), Second()), Ramp("old"), Ramp("dec"), (298, 400, 2000), (5, 3, 3))


@pytest.mark.parametrize(
    "origin,old_block,dec_block,count,expected_r",
    [
        ((2905, 3161, 10764), "168_49_45", "161_90_91", 13814, 0.931521815),
        # Deliberately adverse. Lowest original-A grid correlation in results/eval_grid.csv.
        ((5769, 3145, 19153), "299_49_90", "300_91_44", 13032, 0.032631633),
    ],
)
def test_cached_crop_only(monkeypatch, origin, old_block, dec_block, count, expected_r):
    root = os.environ.get("PHERC1447_CACHE")
    if not root:
        pytest.skip("Set PHERC1447_CACHE to use the optional offline crop fixtures")
    root = Path(root)
    files = [root / "harm1447.json"]
    for scan, block in (("old", old_block), ("dec", dec_block)):
        files += [root / scan / "0" / "zarr.json", root / scan / "0" / "blocks" / (block + ".bin")]
    if not all(p.is_file() for p in files):
        pytest.skip("This optional crop is missing from the local cache")
    monkeypatch.setattr(volumes, "cached", lambda path, loader: path.read_bytes())
    model = load(root)
    source = volumes.Volume("old", 0, root)
    target = volumes.Volume("dec", 0, root)
    arrays, info = extract(model, source, target, origin, (24,) * 3)
    keep = arrays["paired_valid"].astype(bool)
    assert info["paired_valid"] == keep.sum() == count and keep[12, 12, 12]
    assert np.corrcoef(arrays["source"][keep], arrays["remount"][keep])[0, 1] == pytest.approx(
        expected_r, abs=2e-6, rel=0
    )
    # A mapped point is a C sampling address, not an instruction to invert.
    center = np.array([arrays["remount_" + axis][12, 12, 12] for axis in "xyz"])
    np.testing.assert_allclose(center, model.old_to_new([info["center_xyz"]])[0], atol=1e-7, rtol=0)
