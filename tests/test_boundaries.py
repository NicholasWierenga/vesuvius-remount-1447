"""Regression checks for the supplied coordinates, data split and file contents."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pytest
from scipy.spatial import cKDTree

from scrollphase.model import ORIGINAL, RECON, PARAMETERS, load_model
from scrollphase.mesh import _metadata
from scrollphase.fit import validate_training, validate_records
from scrollphase.prior import matrix_inverse, affine
from scroll1447.volumes import parse_index
import google_crc32c

ROOT = Path(__file__).resolve().parents[1]


def test_model_identity_and_xyz():
    assert (
        hashlib.sha256(PARAMETERS.read_bytes()).hexdigest()
        == "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"
    )
    p = [[4656.0, 3713.0, 13626.0]]
    old = load_model()
    sharp = load_model("PHerc1447-sharp")
    assert (old.old_id, sharp.old_id) == (ORIGINAL, RECON)
    np.testing.assert_allclose(
        old.old_to_new(p), [[4014.186336, 5240.705159, 13347.268331]], rtol=0, atol=3e-5
    )
    np.testing.assert_allclose(
        sharp.old_to_new(p), [[4014.139748, 5240.618425, 13381.985548]], rtol=0, atol=3e-5
    )
    with pytest.raises(ValueError):
        load_model("PHerc139")
    for bad in [[np.nan, 2, 3], [[np.inf, 1.0, 2.0]], [[3.0, 2.0]]]:
        with pytest.raises(ValueError):
            old.old_to_new(bad)


@pytest.mark.parametrize("key", ["PHerc1447", "PHerc1447-sharp"])
def test_round_trip_and_local_orientation(key):
    m = load_model(key)
    p = np.random.default_rng(1447).uniform([1500, 1600, 2200], [6700, 6600, 22200], size=(4000, 3))
    q = m.old_to_new(p)
    np.testing.assert_allclose(m.new_to_old(q), p, rtol=0, atol=0.0001)
    jac = np.stack(
        [(m.old_to_new(p + 0.1 * e) - m.old_to_new(p - 0.1 * e)) / 0.2 for e in np.eye(3)], axis=2
    )
    det = np.linalg.det(jac)
    assert 1.1 < det.min() <= det.max() < 1.3


def test_frozen_sites_and_fit_inputs():
    train = ROOT / "calibration/train.jsonl"
    dense = ROOT / "calibration/dense.jsonl"
    validate_training(train, dense)
    s = json.loads((ROOT / "sites.json").read_bytes())
    assert {
        k: len([v for v in s if v["split"] == k]) for k in ["train", "dev", "eval", "reserve"]
    } == {"train": 960, "dev": 192, "eval": 336, "reserve": 192}
    for name in ("old", "sharp", "dec"):
        occupied = np.array([v[name] for v in s])
        assert cKDTree(occupied).query(occupied, k=2, p=np.inf)[0][:, 1].min() >= 2
        if name != "old":
            extra = np.array([v[name] for v in json.loads((ROOT / "extra.json").read_bytes())])
            held = np.array([v[name] for v in s if v["split"] != "train"])
            assert cKDTree(extra).query(held, p=np.inf)[0].min() >= 4


def test_fitting_rejects_wrong_rows(tmp_path):
    train = ROOT / "calibration/train.jsonl"
    first = json.loads(train.read_text().splitlines()[0])
    original = first["row"].copy()
    dest = tmp_path / "bad.jsonl"
    first["row"]["split"] = "dev"
    dest.write_text(json.dumps(first))
    with pytest.raises(ValueError, match="mismatch"):
        validate_records(dest, [original])
    with pytest.raises(ValueError, match="records"):
        validate_records(dest, [original, original])


def test_affine_inverse_order():
    a = np.array(
        [[-1.06, -0.012, 0.002, 8973], [0.011, -1.059, -0.002, 9158], [0.002, -0.002, 1.063, -1132]]
    )
    q = np.array([[2250, 3580, 12569], [3615, 4182, 11214]])
    np.testing.assert_allclose(affine(affine(q, a), matrix_inverse(a)), q, atol=1e-8)


def test_shard_integrity():
    body = np.array([0, 306], dtype="<u8").tobytes()
    payload = body + google_crc32c.value(body).to_bytes(4, "little")
    assert parse_index(payload, 1)[0, 0, 0].tolist() == [0, 306]
    with pytest.raises(ValueError, match="CRC32C"):
        parse_index(b"\x01" + payload[1:], 1)
    with pytest.raises(ValueError):
        parse_index(payload[1:], 1)


def test_mesh_release_digests():
    root = ROOT / "transferred"
    lines = (root / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 24
    for line in lines:
        h, name = line.split("  ", 1)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == h


def test_nader_native_metadata(tmp_path):
    inp = {
        "format": "tifxyz",
        "type": "seg",
        "scale": [0.25, 0.25],
        "area_vx2": 15.0,
        "uuid": "PHerc1447_w060",
        "voxel_size_um": 8.64,
        "coordinate_frame": (
            "XYZ in native (L0) voxels of the PHerc1447 8.64 um volume; "
            "scale = tifxyz grid density relative to the rendered layers"
        ),
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
    }
    p = tmp_path / "meta.json"
    p.write_text(json.dumps(inp))
    assert _metadata(tmp_path, load_model(), None)["volume"] == ORIGINAL
    with pytest.raises(ValueError):
        _metadata(tmp_path, load_model("PHerc1447-sharp"), None)
    for name, value in [
        ("volume", "20250521151220"),
        ("coordinate_frame", "t2"),
        ("scale", [0.05, 0.05]),
        ("uuid", "unknown"),
    ]:
        p.write_text(json.dumps(dict(inp, **{name: value})))
        with pytest.raises(ValueError):
            _metadata(tmp_path, load_model(), None)
