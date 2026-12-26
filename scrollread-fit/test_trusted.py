"""CPU-only smoke. Set SCROLLREAD_CHECKOUT to a clean local pinned checkout."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import trusted


class RejectionTests(unittest.TestCase):
    def test_synthetic_wrong_checkout_does_not_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "--quiet", "--template=", str(root)], check=True)
            (root / ".git" / "HEAD").write_text("1"*40 + "\n", encoding="ascii")
            (root / "scrollread").mkdir()
            (root / "scrollread" / "__init__.py").write_text(
                "raise AssertionError('executed unchecked package')", encoding="ascii")
            with self.assertRaises(ValueError):
                trusted.import_pinned(root)


@unittest.skipUnless(os.getenv("SCROLLREAD_CHECKOUT"), "Provide SCROLLREAD_CHECKOUT")
class CheckoutTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["SCROLLREAD_CHECKOUT"]).resolve()

    def test_modified_bytes_rejected_before_compile(self):
        read = Path.read_bytes
        target = self.root/"scrollread"/"move.py"
        with patch.object(Path, "read_bytes", lambda p: b"raise AssertionError" if p == target else read(p)):
            with self.assertRaisesRegex(ValueError, "checksum"):
                trusted.import_pinned(self.root)

    def test_checked_modules_and_relative_imports(self):
        from types import ModuleType
        decoy = ModuleType("scrollread.scan")
        original = sys.path.copy()
        with patch.dict(sys.modules, {"scrollread.scan":decoy}):
            move, scan = trusted.import_pinned(self.root)
            self.assertIsNot(scan, decoy)
            self.assertIs(move.Files, scan.Files)
            self.assertIs(move.Line, scan.Line)
            self.assertEqual(original, sys.path)
            self.assertEqual(sys.modules[scan.__package__].__path__, [])
            import numpy as np
            p = np.array([[1., 3., 2.]])
            np.testing.assert_equal(move.Move(np.eye(3), np.zeros(3))(p), p)
            with tempfile.TemporaryDirectory() as tmp:
                meta = dict(shape=[64]*3, chunks=[64]*3, dtype="|u1", compressor=None)
                (Path(tmp)/".zarray").write_text(json.dumps(meta), encoding="ascii")
                self.assertEqual(scan.Files(Path(tmp).as_posix()+"/",64).shape, (64,)*3)


if __name__ == "__main__":
    unittest.main()
