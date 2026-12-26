"""End-to-end safeguards exercised on artificial coordinates and tiny meshes."""

import csv
import json

import numpy as np
import pytest
import tifffile

import hybrid
from hybrid import A, B, C, Hybrid
from hybrid.__main__ import main
from hybrid.crops import save


class First:
    def to_new(self, x, part, normal):
        return x + [0.5, 0.25, -0.5]

    def to_old(self, x, part, normal):
        return x - [0.5, 0.25, -0.5]


class Second:
    old_id, new_id, recon = B, C, None

    def old_to_new(self, x, *, corrected):
        return x + [1.0, 2.0, 3.0]

    def new_to_old(self, x, *, corrected):
        return x - [1.0, 2.0, 3.0]


def test_transform_lost_rows():
    first = First()
    first.to_new = lambda xyz, part, n: xyz[:1]
    with pytest.raises(ValueError, match="number"):
        Hybrid(first, Second()).old_to_new([[3, 4, 5], [6, 7, 8]])


def test_csv_round_trip_and_misdeclared_source(tmp_path, monkeypatch):
    monkeypatch.setattr("hybrid.__main__.load", lambda cache: Hybrid(First(), Second()))
    src, dest, back = [tmp_path / name for name in ("a.csv", "c.csv", "again.csv")]
    src.write_text(f"volume_id,z,x,id,y\n{A},3000,511,test,500\n")
    main(["points", str(src), str(dest), "--source-id", A])
    with dest.open() as f:
        assert list(csv.reader(f))[1] == [C, "3002.5", "512.5", "test", "502.25"]
    with pytest.raises(SystemExit):
        main(["points", str(dest), str(back), "--source-id", A])
    assert not back.exists()
    main(["points", str(dest), str(back), "--source-id", C])
    with back.open() as f:
        assert list(csv.reader(f))[1] == [A, "3000.0", "511.0", "test", "500.0"]
    with pytest.raises(SystemExit):
        main(["points", str(src), str(dest), "--source-id", A])


@pytest.mark.parametrize("common", [False, True])
def test_masked_mesh(tmp_path, common):
    src, dst = tmp_path / "orig", tmp_path / "transfer"
    src.mkdir()
    meta = {"format": "tifxyz", "volume_id": A, "scale": [0.05, 0.05], "mask": "mask.tif"}
    (src / "meta.json").write_text(json.dumps(meta))

    def save_plane(key, values):
        tifffile.imwrite(src / (key + ".tif"), values, metadata=None)

    for k, value in zip("xyz", (511, 500, 3000)):
        plane = np.full((3, 4), value, np.float32)
        plane[0, 0] = -1
        save_plane(k, plane)
    mask = np.full((6, 8), 255, "u1")
    mask[3, 5] = 0
    save_plane("mask", mask)
    model = Hybrid(First(), Second())
    info = hybrid.mesh(model, src, dst, common_raster=common)
    assert info["valid"] == 10 and info["masked"] == 1 and info["holes"] == 1
    assert info["hybrid"]["route"] == [A, B, C]
    assert info["target_scale_xy"] == pytest.approx([0.05 * (1 if common else 8.139 / 8.64)] * 2)
    assert json.loads((dst / "meta.json").read_text())["scrollphase"] == info
    out = tifffile.imread(dst / "x.tif")
    assert out[0, 0] == out[1, 2] == -1 and out[2, 3] == 512.5
    np.testing.assert_array_equal(tifffile.imread(dst / "mask.tif"), (out >= 0) * 255)
    np.testing.assert_array_equal(tifffile.imread(src / "mask.tif"), mask)
    with pytest.raises(FileExistsError):
        hybrid.mesh(model, src, dst)


def test_offline_cache_failure(tmp_path, monkeypatch):
    def deny(*a, **kw):
        pytest.fail("Attempted network access")

    monkeypatch.setattr("scroll1447.volumes.fetch", deny)
    monkeypatch.setattr("requests.get", deny)
    with pytest.raises(FileNotFoundError):
        hybrid.load(tmp_path)
    path = tmp_path / "harm1447.json"
    path.write_bytes(b"{}")
    for fn in (hybrid.load, hybrid.fetch):
        with pytest.raises(ValueError, match="pinned"):
            fn(tmp_path)
    assert path.read_bytes() == b"{}"
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        save(Hybrid(First(), Second()), tmp_path, out, [400, 500, 8000], [5] * 3)
    assert not out.exists()


def test_compressed_control_download_and_bad_digest(tmp_path, monkeypatch):
    import gzip
    from hashlib import sha256
    from io import BytesIO

    import requests
    from scrollphase.compare import EXTERNAL
    from urllib3 import HTTPResponse

    buf = b'{"fixture":true}'
    digest = sha256(buf).hexdigest()
    monkeypatch.setattr(hybrid, "HARMOS", digest)
    monkeypatch.setitem(EXTERNAL, "harm1447.json", ("https://example.invalid/test", digest))

    def response(url, **kwargs):
        assert url == "https://example.invalid/test" and not kwargs["allow_redirects"]
        result = requests.Response()
        result.status_code = 200
        result.raw = HTTPResponse(
            body=BytesIO(gzip.compress(buf)),
            headers={"Content-Encoding": "gzip"},
            preload_content=False,
        )
        return result

    monkeypatch.setattr(requests, "get", response)
    assert hybrid.fetch(tmp_path / "ok").read_bytes() == buf
    buf = b"wrong"
    with pytest.raises(ValueError, match="pinned"):
        hybrid.fetch(tmp_path / "bad")
    assert not (tmp_path / "bad" / "harm1447.json").exists()
