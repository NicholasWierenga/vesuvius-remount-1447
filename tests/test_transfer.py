"""Geometry and frame safety tests. No network or fitted volume model needed."""

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from scrollphase.mesh import transfer_mesh
from scrollphase.transfer import main, transfer_csv, transfer_points


class Identity:
    scroll = "PHerc1447"
    old_id = "20250521151220"
    new_id = "20261223155235"
    old_um = new_um = 8.64
    old_shape = (24297, 8343, 8343)
    new_shape = (24298, 8343, 8343)

    @staticmethod
    def old_to_new(xyz, *, corrected):
        assert corrected and xyz.dtype == np.float64 and xyz.ndim == 2
        assert xyz.shape[1] == 3 and np.isfinite(xyz).all() and (xyz >= 0).all()
        return xyz

    new_to_old = old_to_new


class Remount(Identity):
    new_id = "20261223111419"
    new_um = 8.139
    new_shape = (23878, 8732, 8732)
    scale_ratio = new_um / Identity.old_um

    def old_to_new(self, xyz, *, corrected):
        return super().old_to_new(xyz, corrected=corrected) / self.scale_ratio + [1, 2, 3]

    def new_to_old(self, xyz, *, corrected):
        return (super().new_to_old(xyz, corrected=corrected) - [1, 2, 3]) * self.scale_ratio


def read_xyz(path):
    return np.stack([tifffile.imread(path / f"{a}.tif") for a in "xyz"], axis=-1)


def read_meta(path):
    return json.loads((path / "meta.json").read_text("utf-8"))


def write_meta(path, meta):
    (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture
def mesh(tmp_path):
    path = tmp_path / "segment-on-20250521151220-8.640um.tifxyz"
    path.mkdir()
    r, c = np.indices((17, 31))
    xyz = np.stack((c * 20, r * 8, 10000 + 0.125 * r + 0.25 * c), axis=-1).astype("f4")
    xyz[2:5, 4:8] = -1
    for axis, a in enumerate("xyz"):
        tifffile.imwrite(path / f"{a}.tif", xyz[..., axis], metadata=None)
    write_meta(
        path,
        {
            "format": "tifxyz",
            "type": "seg",
            "scale": [0.05, 0.125],
            "uuid": "output_tifxyz",
            "area": 888,
            "bbox": [[0, 0, 10000], [600, 128, 10009.5]],
        },
    )
    return path


def test_identity_conserves_every_vertex_hole_and_axis(mesh, tmp_path):
    source = read_xyz(mesh)
    before = {p.name: p.read_bytes() for p in mesh.iterdir()}
    dst = tmp_path / "out.tifxyz"
    report = transfer_mesh(Identity(), mesh, dst)
    out = read_xyz(dst)
    assert out.dtype == np.float32
    assert out.shape == source.shape and out.tobytes() == source.tobytes()
    assert report["source_xyz_sha256"] == report["target_xyz_sha256"]
    assert report["valid"] == 515 and report["holes"] == 12 and report["masked"] == 0
    meta = read_meta(dst)
    assert meta["scale"] == [0.05, 0.125] and meta["bbox"] == read_meta(mesh)["bbox"]
    assert meta["uuid"] != "output_tifxyz" and "area" not in meta
    assert meta["volume_id"] == Identity.new_id and meta["scrollphase"] == report
    assert {p.name: p.read_bytes() for p in mesh.iterdir()} == before
    assert not (dst / "mask.tif").exists()
    with pytest.raises(FileExistsError):
        transfer_mesh(Identity(), mesh, dst)
    with pytest.raises(ValueError, match="outside"):
        transfer_mesh(Identity(), mesh, mesh / "nested")
    with pytest.raises(ValueError, match="mismatch"):
        transfer_mesh(Identity(), dst, tmp_path / "again", source_id=Identity.old_id)


@pytest.mark.parametrize("common", [True, False])
def test_remount_mask_holes_scale_and_bbox(mesh, tmp_path, common):
    mask = np.full((34, 93), 255, dtype="u1")
    mask[33, 92] = 0  # one zero in a 2-by-3 block invalidates the whole vertex
    mask[4, 12] = 0  # a pre-existing hole should be counted only once
    tifffile.imwrite(mesh / "mask.tif", mask)
    raw = read_xyz(mesh)
    raw[0, 1, 0], raw[1, 0, 1], raw[1, 1, 2] = -0.5, np.nan, np.inf
    for i, a in enumerate("xyz"):
        tifffile.imwrite(mesh / f"{a}.tif", raw[..., i], metadata=None)
    dest = tmp_path / "native-on-20261223111419-8.139um.tifxyz"
    model = Remount()
    report = transfer_mesh(model, mesh, dest, common_raster=common)
    assert (report["holes"], report["masked"], report["valid"]) == (15, 1, 511)
    xyz, meta = read_xyz(dest), read_meta(dest)
    v = ((raw >= 0) & np.isfinite(raw)).all(-1)
    v[-1, -1] = False
    np.testing.assert_array_equal(tifffile.imread(dest / "mask.tif"), v * 255)
    np.testing.assert_array_equal(xyz[~v], -1)
    expected = (raw[v].astype(float) * 8.640 / 8.139 + [1, 2, 3]).astype("f4")
    np.testing.assert_array_equal(xyz[v], expected)
    np.testing.assert_array_equal(meta["bbox"], [expected.min(0), expected.max(0)])
    np.testing.assert_allclose(
        meta["scale"], np.array([0.05, 0.125]) * (1 if common else 8.139 / 8.64)
    )


@pytest.mark.parametrize(
    "name",
    [
        "segment-on-20261223111419-8.139um.tifxyz",
        "wrong-on-20250521151220-8.139um.tifxyz",
        "seg-on-20250521151220-8.64um-on-20250521151220-8.64um.tifxyz",
        "20250502205333-on-20250521151220-8.64um.tifxyz",
        "20251105093211-z_dbg_gen_00320",
    ],
)
def test_explicit_source_never_overrides_bad_name(mesh, tmp_path, name):
    p = mesh.rename(tmp_path / name)
    with pytest.raises(ValueError):
        transfer_mesh(Identity(), p, tmp_path / "out", source_id=Identity.old_id)
    assert not (tmp_path / "out").exists()


def test_unnamed_requires_unambiguous_source(mesh, tmp_path):
    raw = mesh.rename(tmp_path / "custom.tifxyz")
    with pytest.raises(ValueError, match="source-id"):
        transfer_mesh(Identity(), raw, tmp_path / "out")
    transfer_mesh(Identity(), raw, tmp_path / "out", source_id=Identity.old_id)
    write_meta(raw, {**read_meta(raw), "volume_id": Identity.old_id})
    transfer_mesh(Identity(), raw, tmp_path / "other")
    with pytest.raises(ValueError, match="mismatch"):
        transfer_mesh(Identity(), raw, tmp_path / "another", source_id=Identity.new_id)


def test_sharp_source_id_required_and_target_name_checked(mesh, tmp_path):
    model = Remount()
    model.old_id, model.old_shape = Identity.new_id, Identity.new_shape
    with pytest.raises(ValueError, match="expected"):
        transfer_mesh(model, mesh, tmp_path / "wrong", source_id=model.old_id)
    sharp = mesh.rename(tmp_path / "independent-trace.tifxyz")
    with pytest.raises(ValueError, match="expected"):
        transfer_mesh(model, sharp, tmp_path / mesh.name, source_id=model.old_id)
    dst = tmp_path / "on-remount.tifxyz"
    report = transfer_mesh(model, sharp, dst, source_id=model.old_id)
    assert report["source_id"] == "20261223155235"
    assert read_meta(dst)["volume_id"] == "20261223111419"


@pytest.mark.parametrize(
    "updates",
    [
        {"format": "obj"},
        {"scale": [0, 1]},
        {"scale": [0.2]},
        {"scale": [True, 0.05]},
        {"scale": [np.nan, 1]},
        {"coordinate_level": 1},
        {"transform": [2, 2, 2]},
        {"volume_id": Identity.old_id, "volume_uuid": Identity.new_id},
        {"mask": "mask.tif"},
        {"bbox": [[0, 0, 0], [5, 5, 5]]},
        {"voxel_size_um": 8.139},
        {"scroll": "PHerc0343"},
    ],
)
def test_bad_metadata_is_rejected(mesh, tmp_path, updates):
    write_meta(mesh, {**read_meta(mesh), **updates})
    with pytest.raises(ValueError):
        transfer_mesh(Identity(), mesh, tmp_path / "out")


@pytest.mark.parametrize(
    "filename,arr",
    [
        ("mask.tif", np.ones((18, 31), "u1")),
        ("mask.tif", np.zeros((17, 31), "u1")),
        ("mask.tif", np.ones((2, 17, 31), "u1")),
        ("mask.tiff", np.ones((17, 31), "u1")),
        ("x.tif", np.zeros((17, 30), "f4")),
        ("y.tif", np.zeros((17, 31), "i4")),
    ],
)
def test_incompatible_files_are_rejected(mesh, tmp_path, filename, arr):
    tifffile.imwrite(mesh / filename, arr, photometric="minisblack")
    with pytest.raises(ValueError):
        transfer_mesh(Identity(), mesh, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_failure_is_all_or_nothing(mesh, tmp_path):
    model = Identity()
    model.old_shape = (100, 9000, 9000)
    with pytest.raises(ValueError, match="source"):
        transfer_mesh(model, mesh, tmp_path / "out")
    model.old_shape = Identity.old_shape
    model.new_shape = (10000, 9000, 9000)
    with pytest.raises(ValueError, match="target"):
        transfer_mesh(model, mesh, tmp_path / "out")
    model.old_to_new = lambda xyz, **kw: np.full_like(xyz, np.nan)
    with pytest.raises(ValueError, match="nonfinite"):
        transfer_mesh(model, mesh, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    (mesh / "z.tif").unlink()
    with pytest.raises(ValueError, match="z.tif"):
        transfer_mesh(Identity(), mesh, tmp_path / "out")


def test_chunked_xyz_forward_and_inverse():
    source = np.random.default_rng(37).uniform([0, 0, 0], [8000, 8000, 22000], (20003, 3))
    model = Remount()
    target = transfer_points(model, source, source_id=model.old_id)
    np.testing.assert_allclose(target, source / model.scale_ratio + [1, 2, 3], rtol=1e-14)
    np.testing.assert_allclose(
        transfer_points(model, target, source_id=model.new_id), source, rtol=1e-14, atol=1e-11
    )
    for bad in ([[-1, 0, 0]], [[8343, 0, 1]], [[0, np.nan, 0]], [[0, 1]], []):
        with pytest.raises(ValueError):
            transfer_points(model, bad, source_id=model.old_id)
    with pytest.raises(ValueError):
        transfer_points(model, source, source_id="unknown")


def test_cli_csv_and_mesh(mesh, tmp_path, monkeypatch, capsys):
    model = Remount()
    monkeypatch.setitem(
        sys.modules, "scrollphase.model", SimpleNamespace(load_model=lambda key: model)
    )
    src, dest = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text(f"id,z,y,x,volume_id\nA,100,15,6,{model.old_id}\n", encoding="utf-8")
    main(["points", model.scroll, str(src), str(dest), "--source-id", model.old_id])
    assert json.loads(capsys.readouterr().out)["target_id"] == model.new_id
    with dest.open() as s:
        row = next(csv.DictReader(s))
    assert row["volume_id"] == model.new_id and row["id"] == "A"
    np.testing.assert_allclose(
        [float(row[k]) for k in "xyz"], [6, 15, 100] / np.float64(model.scale_ratio) + [1, 2, 3]
    )
    with pytest.raises(ValueError, match="volume"):
        transfer_csv(model, dest, tmp_path / "bad.csv", source_id=model.old_id)
    with pytest.raises(FileExistsError):
        transfer_csv(model, src, dest, source_id=model.old_id)
    main(["mesh", model.scroll, str(mesh), str(tmp_path / "grid"), "--common-raster"])
    assert json.loads(capsys.readouterr().out)["raster"] == "common"
