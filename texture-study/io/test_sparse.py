"""Synthetic fixtures only. No external data or network."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sparse_ct as s
from scipy.ndimage import map_coordinates


def index(payloads):
    table = np.full((16, 16, 16, 2), s.NULL, dtype="<u8")
    data = bytearray()
    for c, payload in payloads.items():
        table[c] = (len(data), len(payload))
        data.extend(payload)
    raw = table.tobytes()
    return raw + s.google_crc32c.value(raw).to_bytes(4, "little"), bytes(data)


def frame(a):
    return s.vc_delta3d.compress(a.tobytes(), 64, 64, 64, 1)


class Smoke(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.kw = {
            "ink_chunks": root / "flat",
            "parent_data": root / "parent",
            "cache": root / "private",
        }
        self.xyz = np.array(
            [[63.25, 63.33, 63.75], [64, 64, 64], [63, 63, 63], [64.99, 63.45, 61.1]]
        )
        self.volume = np.random.default_rng(7).integers(
            0, 256, size=(128, 128, 128), dtype=np.uint8
        )
        self.ref = map_coordinates(
            self.volume, self.xyz[:, ::-1].T, order=1, output=np.float64
        )

    def test_A(self):
        p = self.kw["ink_chunks"] / "old"
        p.mkdir(parents=True)
        (p / "0_0_0").write_bytes(self.volume.tobytes())
        v = s.Volume("A", **self.kw)
        cells = v.plan(self.xyz)
        self.assertEqual(cells, [(0, 0, 0)])
        np.testing.assert_array_equal(v.sample(self.xyz), self.ref)
        self.assertEqual(v.prefetch(cells)["transfer_bytes"], 0)
        self.assertFalse(self.kw["cache"].exists())
        self.assertEqual(len(v.plan([[127.9] * 3], 0)), 8)
        self.assertTrue(np.isnan(v.sample([[130] * 3], strict=False)).all())
        with self.assertRaises(FileNotFoundError):
            v.sample([[130] * 3])
        with self.assertRaises(ValueError):
            v.plan([[0, 5, 10]])
        with self.assertRaises(ValueError):
            v.read(["../", 0, 0])
        with self.assertRaises(IndexError):
            v.read([-1, 0, 0])
        self.assertTrue(np.isnan(v.sample([[0, -1, 2]], strict=False)).all())

    def test_B_join(self):
        p = self.kw["ink_chunks"] / "vctomo"
        p.mkdir(parents=True)
        r = self.kw["parent_data"] / "sharp" / "0"
        (r / "blocks").mkdir(parents=True)
        (r / "index").mkdir()
        items = {}
        for i, c in enumerate(np.ndindex((2, 2, 2))):
            z, y, x = [k * 64 for k in c]
            items[c] = frame(self.volume[z : z + 64, y : y + 64, x : x + 64])
            f = (
                (p / s._file_name(c))
                if i % 2 == 0
                else (r / "blocks" / (s._file_name(c) + ".bin"))
            )
            f.write_bytes(items[c])
        idx, _ = index(items)
        path = r / "index" / "0_0_0.bin"
        path.write_bytes(idx)
        v = s.Volume("B", **self.kw)
        self.assertEqual(v.summary(v.plan(self.xyz))["missing"], 0)
        self.assertEqual(v.prefetch(v.plan(self.xyz))["transfer_bytes"], 0)
        np.testing.assert_allclose(v.sample(self.xyz), self.ref, atol=1e-12)
        np.testing.assert_allclose(
            v.sample(self.xyz.reshape(2, 2, 3)), self.ref.reshape(2, 2)
        )
        self.assertFalse(self.kw["cache"].exists())
        path.write_bytes(idx[:-1] + bytes([idx[-1] ^ 1]))
        with self.assertRaises(ValueError):
            s.Volume("B", **self.kw).read((0, 0, 0))

    def test_C_mock_fetch(self):
        v = s.Volume("C", **self.kw)
        cells = v.plan(self.xyz)
        self.assertEqual(len(cells), 8)
        with self.assertRaises(FileNotFoundError):
            v.prefetch(cells)
        self.assertFalse(self.kw["cache"].exists())
        items = {}
        for c in cells:
            z, y, x = [k * 64 for k in c]
            items[c] = frame(self.volume[z : z + 64, y : y + 64, x : x + 64])
        idx, data = index(items)

        def fixture(url, n, span):
            if span[0] < 0:
                return idx
            self.assertEqual(span[1] - span[0] + 1, n)
            return data[span[0] : span[1] + 1]

        with patch.object(s, "_fetch", side_effect=fixture) as fake:
            report = v.prefetch(cells, allow_network=True, workers=6)
            self.assertEqual(fake.call_count, 1 + len(v._jobs(cells)))
            self.assertEqual(report["transfer_bytes"], len(data) + len(idx))
        np.testing.assert_allclose(v.sample(self.xyz), self.ref, atol=1e-12)
        self.assertEqual(v.summary(cells)["missing"], 0)
        self.assertFalse(self.kw["ink_chunks"].exists())
        self.assertFalse(self.kw["parent_data"].exists())
        self.assertTrue(np.isnan(v.sample([[135, 30, 30]], strict=False)).all())
        self.assertTrue(np.isfinite(v.sample([[127, 30, 30]])).all())
        self.assertTrue(np.isnan(v.sample([[127.1, 30, 30]], strict=False)).all())

    def test_budget(self):
        v = s.Volume("A", **self.kw)
        v.cap = 1
        with patch.object(s, "_fetch") as fake:
            with self.assertRaises(ValueError):
                v.prefetch(v.plan(self.xyz), allow_network=True)
            fake.assert_not_called()
        with self.assertRaises(ValueError):
            s.Volume("A", **(self.kw | {"cache": self.kw["ink_chunks"]}))
        with self.assertRaises(ValueError):
            v.prefetch([], workers=7)

    def test_nonlocal(self):
        p = self.kw["ink_chunks"] / "old"
        p.mkdir(parents=True)
        for fn in ("0_0_0", "1_1_1"):
            (p / fn).write_bytes(self.volume.tobytes())
        v = s.Volume("A", **self.kw)
        pts = np.array([[125.25] * 3, [129.75] * 3])
        ref = map_coordinates(
            self.volume, (pts % 128)[:, ::-1].T, order=1, output=np.float64
        )
        np.testing.assert_allclose(v.sample(pts), ref, atol=1e-10)
        with self.assertRaises(FileNotFoundError):
            v.sample([[127.5] * 3])

    def test_transport(self):
        from unittest.mock import MagicMock

        stub = MagicMock()
        ok = stub.get.return_value.__enter__.return_value
        ok.status_code = 206
        ok.headers = {"Content-Range": "bytes 10-12/200000", "Content-Length": "3"}
        ok.iter_content.return_value = [b"abc"]
        with (
            patch.object(s._LOCAL, "session", stub, create=True),
            patch.object(s.time, "sleep") as sleep,
        ):
            self.assertEqual(s._fetch("unused", 3, (10, 12)), b"abc")
            for bad in [
                "bytes 10-12/16",
                "bytes 9-11/200000",
                "bytes 10-11/200000",
                "",
            ]:
                ok.headers["Content-Range"] = bad
                with self.assertRaises(OSError):
                    s._fetch("unused", 3, (10, 12))
            self.assertEqual(sleep.call_count, 16)
            ok.headers["Content-Range"] = "bytes 10-12/200000"
            ok.iter_content.return_value = [b"ab"]
            with self.assertRaises(OSError):
                s._fetch("unused", 3, (10, 12))
            ok.iter_content.return_value = [b"abcd"]
            with self.assertRaises(OSError):
                s._fetch("unused", 3, (10, 12))
            ok.iter_content.return_value = [b"abc"]
            ok.headers["Content-Range"] = "bytes 199997-199999/200000"
            self.assertEqual(s._fetch("unused", 3, (-3, -1)), b"abc")
            ok.status_code = 200
            with self.assertRaises(OSError):
                s._fetch("unused", 3, (-3, -1))
            ok.status_code = 200
            self.assertEqual(s._fetch("unused", 3), b"abc")


if __name__ == "__main__":
    unittest.main()
