"""Synthetic D0/F2 contracts. Run from the 841 module root. No pair841 or CT access."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import acquire841 as acquire
import local841 as local
import probe841 as probe


D = np.array([2, 5, 7])
F = np.array([11, 14, 3])
SIDE = (64, 64, 64)


class QuarterTurn:
    """Toy D0 to F0 map. Local F2 XYZ is (63 - y, x, z) at integer centers."""
    control = np.zeros((1, 3))
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

    def __init__(self):
        self._d_to_f = self

    def interval_norm(self, distances):
        return 0.  # Pure affine map.

    def forward(self, xyz):
        mapped = (xyz - 64*D) @ self.rotation.T + [63, 0, 0] + 64*F
        return 4*mapped + 1.5

    __call__ = forward

    def jacobian(self, xyz):
        return np.broadcast_to(4*self.rotation, (len(xyz), 3, 3))


def test_acquisition_rejects_before_io(monkeypatch):
    with pytest.raises(ValueError):
        acquire.check("eval")
    with pytest.raises(ValueError):
        acquire.acquire(None, "train", 2, 2, workers=1)
    events = []
    fake = SimpleNamespace(full=lambda frame, block: block[0] >= 0,
                           block_roles=lambda frame, block: "train",
                           read=lambda *args: pytest.fail("Unauthorized read"))
    monkeypatch.setattr(acquire, "check", lambda role: fake)
    monkeypatch.setattr(acquire, "journal", lambda path, event: events.append(event))
    for role, frame, block in (("dev", "D", D), ("train", "X", D), ("train", "D", -D),
                               ("train", "F", F.astype(float))):
        with pytest.raises(ValueError):
            acquire.read(role, frame, block, None, 1)
    assert not events
    fake.read = lambda *args: np.zeros((63, 64, 64), dtype="u1")
    with pytest.raises(ValueError):
        acquire.read("train", "D", D, None, 1)
    assert [row["event"] for row in events] == ["attempt", "error"]


@pytest.mark.parametrize("invalid", [0., np.nan])
def test_positive_corners_and_exterior(invalid):
    a = np.full((8, 9, 10), 37., dtype="f4")
    a[5, 5, 5] = invalid
    near = np.nextafter(4., 5.)
    # At the integer the corner has weight zero. One ULP farther, its tiny
    # positive trilinear weight rounds to zero if accumulated as float32.
    xyz = np.array([[4., 4., 4.], [near]*3, [4.5]*3, [5.]*3, [9., 8., 7.],
                    [-.01, 4., 4.], [9.01, 4., 4.], [np.nan, 4., 4.]])
    expected = [True, False, False, False, True, False, False, False]
    bad = (~np.isfinite(a) | (a <= 0)).astype("f4")
    np.testing.assert_array_equal(local.eligible(bad, xyz), expected)
    samples, valid = probe.corners_only(a, xyz)
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_array_equal(samples[valid], [37., 37.])


def test_mask_edges_do_not_create_texture_or_coverage():
    prior = QuarterTurn()
    fixed = np.zeros(SIDE, dtype="u1")
    fixed[9:55, 8:58, 7:56] = 89
    blank = np.zeros_like(fixed)
    assert local.align(prior, D, F, fixed, blank)["reason"] == "support"
    assert probe.probe(prior, D, F, fixed, blank)["reason"] == "low_support"
    for shift in (0, 3):
        partner = np.zeros_like(fixed)
        partner[9:55, 8:58, 7+shift:56+shift] = 142
        f = np.rot90(partner, -1, axes=(1, 2)).copy()
        for method in (local.align, probe.probe):
            answer = method(prior, D, F, fixed, f)
            assert not answer["accepted"] and answer["reason"] == "flat"


def test_known_signed_residual_and_voxel_center():
    prior = QuarterTurn()
    rng = np.random.default_rng(841)
    texture = gaussian_filter(rng.standard_normal(SIDE, dtype="f4"), 1.1)
    fixed = np.clip(120 + 30*texture/texture.std(), 1, 255).astype("u1")
    shifted = np.zeros_like(fixed)
    shifted[:-1, :, 1:] = fixed[1:, :, :-1]  # XYZ displacement (+1, 0, -1).
    moving = np.rot90(shifted, -1, axes=(1, 2)).copy()
    _, sampled, _, valid, _ = probe.resample(prior, D, F, fixed, moving)
    assert valid[32, 32, 32]
    np.testing.assert_array_equal(sampled[valid], shifted[valid])
    # A +1 D0 x residual must increase F2 y rather than F2 x. Test both
    # estimators against a manually constructed frame, independent of scan data.
    for method in (local.align, probe.probe):
        result = method(prior, D, F, fixed, moving)
        assert result["accepted"], result["reason"]
        center, change = np.asarray(result["xyz"]), np.asarray(result["shift_xyz"])
        np.testing.assert_allclose(change, [1, 0, -1], atol=.06, rtol=0)
        target_f2 = (prior.forward(center+change) - 1.5)/4 - 64*F
        x, y, z = center - 64*D
        np.testing.assert_allclose(target_f2, [63-y, x+1, z-1], atol=.06, rtol=0)
