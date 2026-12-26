"""Run python -B -m unittest test_prepare. Set PHERC1447_RECORDINGS for local replay."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import prepare as p


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_plan(self):
        records = list(p._plan())
        self.assertEqual(len(set(name for name, _, _ in records)), 24)
        self.assertEqual(len(set(url for _, url, _ in records)), 24)
        listings = set()
        for _, url, cap in records:
            self.assertTrue(url.startswith(p.BASE))
            parts = urlsplit(url)
            if parts.query:
                q = parse_qs(parts.query)
                self.assertEqual(parts.path, "/")
                self.assertEqual(q["list-type"], ["2"])
                self.assertEqual(q["max-keys"], ["1000"])
                listings.add(q["prefix"][0])
            else:
                self.assertTrue(parts.path.endswith("/zarr.json"))
                self.assertEqual(cap, 4096)
        self.assertEqual(listings, {f"{p.SITE}/volumes/{vol}/{i}/"
                                    for vol in p.VOLUMES.values() for i in (3, 4, 5)})

    def test_no_implicit_network(self):
        with patch.object(p, "build_opener", side_effect=AssertionError("Offline")):
            for kw in ({}, {"from_cache":self.base}, {"from_cache":self.base, "fetch":True}):
                with self.assertRaises(ValueError):
                    p.prepare(self.base/"out", **kw)
            self.assertFalse((self.base/"out").exists())

    def test_cap_and_redirect(self):
        class Large(BytesIO):
            status, headers = 200, {}
            def geturl(self):
                return next(p._plan())[1]
        with patch.object(p, "build_opener") as opener:
            opener.return_value.open.return_value = Large(b"x"*4097)
            with self.assertRaisesRegex(ValueError, "oversized"):
                p.prepare(self.base/"out", fetch=True)
            self.assertEqual(opener.return_value.open.call_count, 1)
        with self.assertRaisesRegex(ValueError, "redirect"):
            p._NoRedirect().redirect_request()
        self.assertFalse((self.base/"out").exists())

    @unittest.skipUnless(os.environ.get("PHERC1447_RECORDINGS"), "Local source recordings optional")
    def test_recorded_inputs(self):
        cache = Path(os.environ["PHERC1447_RECORDINGS"])
        work = self.base/"work"
        with patch.object(p, "build_opener", side_effect=AssertionError("Offline")):
            target = p.prepare(work, from_cache=cache)
            self.assertEqual(target, p.prepare(work))
            self.assertEqual(sha256(target.read_bytes()).hexdigest(), p.CATALOG_SHA256)
            catalog = json.loads(target.read_bytes())
            self.assertEqual(catalog["charged_bytes"], 364792)
            self.assertEqual(len(catalog["levels"]), 6)
            self.assertEqual(len(list((work/"sourceaudit").glob("*.json"))), 18)
            self.assertEqual(len(list(target.parent.glob("*.xml"))), 6)
            old = work/"sourceaudit"/"PHerc1447-main-0.json"
            corrupt = b"!" + old.read_bytes()[1:]
            old.write_bytes(corrupt)
            with self.assertRaisesRegex(ValueError, "recordings differ"):
                p.prepare(self.base/"bad", from_cache=work)
            self.assertFalse((self.base/"bad").exists())
            with self.assertRaisesRegex(ValueError, "Existing record differs"):
                p.prepare(work, from_cache=cache)
            self.assertEqual(old.read_bytes(), corrupt)


if __name__ == "__main__":
    unittest.main()
