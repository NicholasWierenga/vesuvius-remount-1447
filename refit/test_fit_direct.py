"""Offline tests of direct-fit boundaries. No scan data or registration required."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fit_direct as fd
import google_crc32c
import numpy as np


class Driver(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_cache(self):
        raw = b"x" * 16
        idx = raw + google_crc32c.value(raw).to_bytes(4, "little")
        url = fd.URLS[fd.B] + "/0/c/1/2/3"

        class Source:
            def __call__(self, url, start, end, suffix):
                if url.endswith("zarr.json"):
                    return b"{}"
                if url.endswith("/9"):
                    return None
                return idx if suffix else b"abc"

        store = fd.DirectCache(self.root, offline=False, http=Source())
        self.assertEqual(store(url, 2, 5), b"abc")
        self.assertEqual(store(url, suffix=20), idx)
        self.assertIsNone(store(url[:-1] + "9", suffix=20))
        self.assertEqual(store(fd.URLS[fd.C] + "/zarr.json"), b"{}")
        self.assertEqual(store.counts["network_bytes"], 25)
        replay = fd.DirectCache(self.root)
        self.assertEqual(replay(url, 2, 5), b"abc")
        self.assertEqual(replay(url, suffix=20), idx)
        self.assertIsNone(replay(url[:-1] + "9", suffix=20))
        self.assertEqual(replay.counts["network_bytes"], 0)
        with self.assertRaises(FileNotFoundError):
            replay(url, 6, 9)
        with self.assertRaises(ValueError):
            replay(fd.URLS[fd.C] + "/../zarr.json")
        with self.assertRaises(ValueError):
            replay("https://example.invalid/0/c/1/2/3", 2, 5)
        target = self.root / "b-0" / "b-0_c_1_2_3-s20"
        target.write_bytes(b"!" * 20)
        with self.assertRaises(ValueError):
            replay(url, suffix=20)

    def test_stage_boundary(self):
        driver = self

        class Level:
            url = fd.URLS[fd.C] + "/0"
            scale = 1

            def read(self, lo, hi):
                return None

        def register(*args, **kwargs):
            Level().read([0, 0, 0], [1, 1, 1])
            a = np.zeros(3)
            return None, [{"fixed": a, "moving": a}], [True], [], None

        def link(catalog, scroll, moving, fixed, out, start, seed, remounted):
            driver.assertEqual(
                (scroll, moving, fixed, start, seed, remounted),
                (fd.SCROLL, fd.C, fd.B, None, 0, True),
            )
            driver.assertEqual(
                catalog["samples"][scroll]["volumes"][moving]["properties"][
                    "pixel_size_um"
                ],
                8.139,
            )
            cli.register()
            driver.assertTrue((Path(out) / "frozen.json").is_file())
            Level().read([10, 10, 10], [11, 11, 11])
            folder = Path(out) / fd.FOLDER
            folder.mkdir()
            (folder / "transform.json").write_text("{}")
            (folder / "report.json").write_text('{"seconds":99}')

        def write(path, fixed_name, matrix, fixed, moving, fit):
            driver.assertEqual(fixed_name, fd.LONG[fd.B])
            driver.assertEqual(fit, {"history": []})
            fake = {
                "fixed_volume": fixed_name,
                "schema_version": "1.3.0",
                "fixed_landmarks": fixed.tolist(),
                "moving_landmarks": moving.tolist(),
                "deformation": {
                    "kernel": "-r",
                    "model": "thin-plate-spline",
                    "inverse": {"test": True},
                },
            }
            path.write_text(json.dumps(fake))

        cli = SimpleNamespace(register=register, link=link)
        volume = SimpleNamespace(Level=Level, fetch=None, _pool=ThreadPoolExecutor(1))
        with patch.object(
            fd, "load", return_value=(cli, SimpleNamespace(write=write), volume)
        ):
            result = fd.run(None, self.root, self.root / "cache", True)
        self.assertFalse(result["frozen"]["matches_reference"])
        self.assertEqual(
            json.loads((self.root / "footprints.json").read_text()),
            [["c", 1, [0, 0, 0], [1, 1, 1]]],
        )
        with self.assertRaises(FileExistsError):
            fd.run(None, self.root, self.root / "cache", True)


if __name__ == "__main__":
    unittest.main()
