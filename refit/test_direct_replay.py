"""Offline checks for the common-support and native-box conventions."""

import hashlib

import numpy as np
import pytest

if __package__:
    from . import direct_replay as replay
else:
    import direct_replay as replay


def test_overlap_half_open_and_axis_order():
    # A source XYZ block index 1,3,5 spans [64,128) x [192,256) x [320,384).
    site = {"sharp": [1, 3, 5], "dec": [0, 0, 0]}
    rows = [
        ["b", 1, [320, 192, 128], [384, 256, 150]],
        ["c", 1, [64, 0, 0], [128, 64, 64]],
        ["b", 2, [160, 96, 32], [192, 128, 64]],
    ]
    assert replay.overlaps(site, replay.native_boxes(rows)) == 0
    rows[0][2][2] = 127
    assert replay.overlaps(site, replay.native_boxes(rows)) == 1
    rows[0][2][2] = 128
    rows[1][2][0] = 63
    assert replay.overlaps(site, replay.native_boxes(rows)) == 1


def test_grid_common_support_and_zeros():
    z, y, x = np.ogrid[:64, :64, :64]
    target = (x + 2 * y + z * 3).astype(np.float32)
    i = np.arange(121)
    xyz = np.stack((i % 11, i // 11, i % 7), axis=-1).astype(float)
    raw = xyz @ [1.0, 2.0, 3.0]
    n, status, cc = replay.grid_score(raw, target, {"first": xyz})
    assert n == 121 and status == "ok" and np.isclose(cc["first"], 1)
    extra = xyz.copy()
    extra[:9, 2] = -0.001
    extra[9, 2] = 63
    extra[10, 2] = 63.001
    n, status, cc = replay.grid_score(raw, target, {"first": xyz, "refit": extra})
    assert n == 111 and status == "ok" and np.isclose(cc["first"], 1)
    assert cc["refit"] < 1
    # Zeros in C must not be removed during common-support scoring.
    target[:] = 0
    n, status, cc = replay.grid_score(raw, target, {"first": xyz})
    assert (n, status, cc) == (121, "low_contrast", {})
    n, status, cc = replay.grid_score(raw[:99], target, {"first": xyz[:99]})
    assert (n, status, cc) == (99, "too_few", {})


def test_cube_requires_file_and_decoded_digest(tmp_path):
    p = tmp_path / "sharp" / "0" / "blocks"
    p.mkdir(parents=True)
    args = (tmp_path, "sharp", [4, 8, 15])
    digest = hashlib.sha256(bytes(64**3)).hexdigest()
    with pytest.raises(FileNotFoundError):
        replay.cube(*args, digest)
    (p / "15_8_4.bin").write_bytes(b"")
    assert not replay.cube(*args, digest).any()
    with pytest.raises(ValueError):
        replay.cube(*args, "0" * 64)
