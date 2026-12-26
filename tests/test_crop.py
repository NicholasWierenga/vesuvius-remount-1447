"""Small analytical checks. No public data, network access or large arrays."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from scrollphase import crop


class Ramp:
    """A linear ramp near the test sites, zero outside the physical volume."""

    shape = (24001, 8010, 8010)
    side = 4

    def __init__(self, *, missing=(), holes=()):
        self.requested = []
        self.missing = set(missing)
        self.holes = set(holes)

    def read_block(self, idx):
        self.requested.append(idx)
        assert all(0 <= i * self.side < s for i, s in zip(idx, self.shape))
        if idx in self.missing:
            return np.zeros((self.side,) * 3, dtype=np.uint8)
        z, y, x = np.indices((self.side,) * 3) + np.array(idx)[:, None, None, None] * self.side
        data = (1 + (x + 2 * y + 3 * z) % 240).astype(np.uint8)
        for x0, y0, z0 in self.holes:
            data[(x == x0) & (y == y0) & (z == z0)] = 0
        return data


def model(delta=(0, 0, 0), source=crop.ORIGINAL):
    return SimpleNamespace(
        old_shape=Ramp.shape,
        new_shape=Ramp.shape,
        old_id=source,
        new_id="20261223111419",
        old_um=8.64,
        new_um=8.139,
        scroll="PHerc1447",
        old_to_new=lambda p: p + delta,
    )


def test_fractional_zyx_across_blocks():
    source, target = Ramp(), Ramp()
    a, info = crop.extract(model((0.25, 0.5, 0.75)), source, target, (302, 305, 2002), (7, 4, 3))
    z, y, x = np.indices((3, 4, 7))
    expected = 1 + (x + 302 + 2 * (y + 305) + 3 * (z + 2002)) % 240
    np.testing.assert_array_equal(a["source"], expected)
    np.testing.assert_allclose(a["remount"], expected + 3.5)
    for axis, values in zip("xyz", (x + 302.25, y + 305.5, z + 2002.75)):
        np.testing.assert_array_equal(a["remount_" + axis], values)
    assert np.all(a["paired_valid"]) and info["paired_valid"] == 84
    assert len(source.requested) == len(set(source.requested)) == 12
    assert len(target.requested) == len(set(target.requested)) == 12


def test_zero_weight_hole_integer_boundary_and_sparse_block():
    data = Ramp(holes=[(302, 304, 2000)], missing=[(500, 76, 76)])
    p = np.array(
        [
            [301, 304, 2000],
            [301.001, 304, 2000],
            [303.1, 304, 2000],
            [304, 304, 2000],
            [303, 304, 2000],
            [np.nan, 304, 2000],
        ]
    )
    values = crop._resample(data, p)
    assert (values > 0).tolist() == [True, False, False, False, True, False]
    edge = np.array([[8009, 8009, 24000], [8009.01, 8009, 24000], [-0.01, 0, 0]])
    assert (crop._resample(data, edge) > 0).tolist() == [True, False, False]
    assert crop._resample(data, np.array([[9000.0, 0, 0]])).tolist() == [0]


def test_unmeasured_center_never_accepted():
    source = Ramp(holes=[(302, 305, 2002)])
    args = model(), source, Ramp(), (301, 304, 2001), (3, 3, 3)
    with pytest.raises(ValueError, match="Centre"):
        crop.extract(*args)
    a, info = crop.extract(*args, allow_extrapolation=True)
    assert not info["center_accepted"]
    assert info["paired_valid"] == 26 and a["paired_valid"][1, 1, 1] == 0
    assert a["remount_valid"][1, 1, 1] == 1
    assert a["source_valid"][1, 1, 1] == 0
    with pytest.raises(ValueError, match="No jointly"):
        crop.extract(
            model((10000, 0, 0)),
            Ramp(),
            Ramp(),
            (301, 304, 2001),
            (1, 2, 3),
            allow_extrapolation=True,
        )


def test_source_and_target_clipping_and_opt_in():
    with pytest.raises(ValueError, match="empirical"):
        crop.extract(model(), Ramp(), Ramp(), (300, 301, 1799), (3, 2, 4))
    a, info = crop.extract(
        model(), Ramp(), Ramp(), (300, 301, 1799), (3, 2, 4), allow_extrapolation=True
    )
    assert info["paired_valid"] == 18 and info["jointly_measured"] == 24
    assert not a["paired_valid"][0].any() and a["paired_valid"][1:].all()
    a, info = crop.extract(
        model((-1, 0, 0)), Ramp(), Ramp(), (-1, 301, 2001), (4, 1, 1), allow_extrapolation=True
    )
    assert a["source_valid"].ravel().tolist() == [0, 1, 1, 1]
    assert a["remount_valid"].ravel().tolist() == [0, 0, 1, 1]
    assert np.isnan(a["remount_x"][0, 0, 0]) and info["paired_valid"] == 0
    assert info["jointly_measured"] == 2


@pytest.mark.parametrize(
    "origin,size",
    [
        ((1, 2), (2, 2, 2)),
        ((300.5, 400, 3000), (2, 2, 2)),
        ((300, 400, 3000), (2, 0, 2)),
        ((300, 400, 3000), (2, 2, crop.MAX_SIDE + 1)),
        ((9000, 400, 3000), (2, 2, 2)),
        ((300, 400, -3), (2, 2, 2)),
    ],
)
def test_bad_request_before_block_io(origin, size):
    vol = Ramp()
    with pytest.raises(ValueError):
        crop.extract(model(), vol, vol, origin, size, allow_extrapolation=True)
    assert not vol.requested


def test_reject_wrong_frame_and_level():
    for attr, value in (("name", "sharp"), ("level", 1), ("shape", (1000, 1000, 1000))):
        source = Ramp()
        setattr(source, attr, value)
        with pytest.raises(ValueError, match="frame|shape"):
            crop.extract(model(), source, Ramp(), (300, 301, 2001), (2, 2, 2))
        assert not source.requested


def test_no_network_for_bad_size_or_nested_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(crop, "Volume", lambda *args: pytest.fail("unexpected volume read"))
    destination = tmp_path / "pair"
    args = [str(destination), "--source-id", crop.ORIGINAL, "--origin", "300", "302", "2003"]
    with pytest.raises(SystemExit):
        crop.main(args + ["--shape", "1", "1", "0"])
    with pytest.raises(SystemExit):
        crop.main(args + ["--shape", "2", "2", "2", "--cache", str(destination / "cache")])
    assert not destination.exists()


@pytest.mark.parametrize("source_id", [crop.ORIGINAL, crop.RECON])
def test_cli_roundtrip_and_no_overwrite(monkeypatch, tmp_path, source_id):
    calls = []
    source_name, key, _ = crop.SOURCES[source_id]
    monkeypatch.setattr(
        crop, "load_model", lambda name: model(source=source_id) if name == key else None
    )
    monkeypatch.setattr(
        crop, "Volume", lambda name, level, cache: calls.append((name, level)) or Ramp()
    )
    destination = tmp_path / "pair"
    args = [
        str(destination),
        "--source-id",
        source_id,
        "--origin",
        "300",
        "302",
        "2003",
        "--shape",
        "5",
        "3",
        "1",
        "--cache",
        str(tmp_path / "cache"),
    ]
    crop.main(args)
    assert calls == [(source_name, 0), ("dec", 0)]
    info = json.loads((destination / "metadata.json").read_text())
    assert info["source_id"] == source_id and info["center_xyz"] == [302, 303, 2003]
    assert info["voxel_size_um"] == 8.64 and info["remount_native_voxel_size_um"] == 8.139
    for name in [
        "source",
        "remount",
        "paired_valid",
        "source_valid",
        "remount_valid",
        "remount_x",
        "remount_y",
        "remount_z",
    ]:
        with tifffile.TiffFile(destination / (name + ".tif")) as f:
            assert f.series[0].axes == "ZYX" and f.asarray().shape == (1, 3, 5)
    np.testing.assert_array_equal(
        tifffile.imread(destination / "source.tif"), tifffile.imread(destination / "remount.tif")
    )
    with pytest.raises(SystemExit):
        crop.main(args)
    assert len(calls) == 2
