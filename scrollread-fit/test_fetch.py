"""Synthetic integrity and accounting checks. No scan, workspace or network needed."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import google_crc32c

import fetch


def shard(spans):
    pairs = list(spans) + [(2**64-1, 2**64-1)] * (8-len(spans))
    table = b"".join(struct.pack("<QQ", *pair) for pair in pairs)
    return b"abcde" + table + struct.pack("<I", google_crc32c.value(table))


class Transport(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.key = fetch.SITE + "/c/0/0/0"
        self.body = shard([(2, 3), (0, 2)])
        self.job = ({"etag": '"test"', "size": len(self.body)}, 2)
        self.bundle = (self.base, self.base/"mirror", {}, {self.key:self.job}, 951)
        self.unit = len(self.body) + 4096
        block = patch("http.client.HTTPSConnection", side_effect=AssertionError("No traffic in tests"))
        block.start()
        self.addCleanup(block.stop)

    def test_table_integrity(self):
        self.assertEqual(fetch.footer(self.body, 2), 2)
        self.assertEqual(fetch.footer(shard([]), 2), 0)
        for invalid in (b"", self.body[:-1], shard([(1, 0)]), shard([(3, 3)]),
                        shard([(1, 3), (3, 2)]), shard([(0, 2**64-1)]), shard([(2**64-1, 1)])):
            with self.assertRaises(ValueError):
                fetch.footer(invalid, 2)

    @patch("fetch.time.sleep")
    def test_retry_and_journal(self, _):
        with patch("fetch.download", side_effect=[OSError(), self.body]):
            fetch.fetch(self.bundle)
        records, charged = fetch.inspect(self.bundle, False)
        self.assertEqual(charged, 951 + 2*self.unit)
        self.assertEqual(records[self.key]["frames"], 2)
        with patch("fetch.download", side_effect=AssertionError("Duplicate request")):
            fetch.fetch(self.bundle)
        with self.assertRaisesRegex(ValueError, "digest"):
            fetch.inspect(self.bundle, True)
        fetch.record(self.base/"receipts.jsonl", records[self.key])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fetch.inspect(self.bundle, False)

    def test_exhausted_budget_includes_previous_attempt(self):
        fetch.record(self.base/"wire.jsonl", {"key":self.key,"reserved":self.unit})
        with patch.object(fetch, "LIMIT", 951 + 2*self.unit - 1):
            with self.assertRaisesRegex(ValueError, "budget"):
                fetch.fetch(self.bundle)

    def test_missing_and_unlisted(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            fetch.inspect(self.bundle, True)
        fetch.put(self.base/"mirror"/self.key, self.body)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            fetch.inspect(self.bundle, False)
        with self.assertRaises(FileExistsError):
            fetch.put(self.base/"mirror"/self.key, b"conflict")


if __name__ == "__main__":
    unittest.main()
