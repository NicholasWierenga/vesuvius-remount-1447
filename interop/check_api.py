"""Optional public API checks. Run with the pinned scroll-relink package available."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import tifffile
from scroll_relink import segments, bend
from scrollphase.model import Transfer
from relink import B, C, for_carry, carry_metadata, carry_mesh


class Compatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bc = for_carry(B, C)
        cls.cb = for_carry(C, B)
        cls.b = np.array([[10018.0, 3627.0, 6236.0], [13410.0, 3878.0, 1705.0]])
        cls.c = np.array(
            [
                [9566.139531244098, 5356.0203974617125, 2331.549422738517],
                [13148.108034803241, 5028.612304307097, 7146.578228180153],
            ]
        )

    def test_crosscheck_known_pherc1447_points(self):
        self.assertIs(type(self.bc), bend.Bend)
        for tr, a, b in ((self.bc, self.b, self.c), (self.cb, self.c, self.b)):
            np.testing.assert_allclose(segments.carry(a, tr), b, atol=2e-5, rtol=0)
            np.testing.assert_allclose(tr.forward(b), a, atol=2e-5, rtol=0)
            np.testing.assert_allclose(tr.backward(a), b, atol=2e-5, rtol=0)
        direct = Transfer(B).old_to_new(self.b[:, ::-1])[:, ::-1]
        np.testing.assert_allclose(
            segments.carry(self.b, self.bc), direct, rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            segments.carry(self.c, self.cb),
            Transfer(B).new_to_old(self.c[:, ::-1])[:, ::-1],
            atol=1e-9,
            rtol=0,
        )

    def test_native_local_linearization(self):
        for tr, fixed, moving in ((self.bc, self.b, self.c), (self.cb, self.c, self.b)):
            matrix = tr.near(fixed[0], reach=1.0)
            center = matrix[:3, :3] @ moving[0] + matrix[:3, 3]
            np.testing.assert_allclose(center, fixed[0], atol=1e-4, rtol=0)
            self.assertGreater(np.linalg.det(matrix[:3, :3]), 0)

    def test_noncontiguous_holes_and_empty(self):
        arr = np.vstack((self.b, [-1.0] * 3, [np.nan] * 3)).reshape(2, 2, 3)
        before = arr.copy()
        result = segments.carry(arr.transpose(1, 0, 2), self.bc).transpose(1, 0, 2)
        np.testing.assert_allclose(result[0], self.c, atol=1e-9, rtol=0)
        self.assertTrue(np.isnan(result[1]).all())
        np.testing.assert_array_equal(before, arr)
        self.assertEqual(segments.carry(np.empty((0, 3)), self.bc).shape, (0, 3))

    def test_wrong_coordinate_or_id_fails(self):
        for x in (
            [1.0, 1.0, np.nan],
            [1.0, np.inf, 1.0],
            [10000.0, 1000.0, -1.0],
            [10000.0, 0.0, 8343.0],
            [0.0, 0.0, 0.0],
        ):
            with self.assertRaises(ValueError):
                segments.carry(np.array([x]), self.bc)
        for source, target in ((B, B), (C, C), ("20250521151220", C)):
            with self.assertRaises(ValueError):
                for_carry(source, target)

    def test_frame_metadata(self):
        original = dict(
            format="tifxyz", uuid="w058", scale=[0.05, 0.05], relinked=dict(to_volume=B)
        )
        updated = carry_metadata(original, self.bc)
        self.assertEqual(updated["volume_id"], C)
        self.assertEqual(updated["scale"], original["scale"])
        self.assertNotIn("relinked", updated)
        self.assertEqual(carry_metadata(updated, self.cb)["volume_id"], B)
        for wrong in (
            dict(original, volume_id=C),
            dict(original, relinked={}),
            dict(original, coordinate_level=1),
            dict(original, uuid="20251105093211"),
        ):
            with self.assertRaises(ValueError):
                carry_metadata(wrong, self.bc)

    def test_incompatible_file_export_is_blocked(self):
        with self.assertRaisesRegex(TypeError, "cannot be serialized"):
            bend.to_json(self.bc)

    def test_conflicting_metadata_refused(self):
        plain = dict(format="tifxyz", volume_id=B, scale=[0.05, 0.05])
        conflicts = [
            (key, C) for key in ("volume_uuid", "volume", "volumeId", "volumeUUID")
        ]
        conflicts.extend(
            [(key, 1) for key in ("level", "coordinate_level", "volume_level")]
        )
        conflicts.extend(
            [
                ("mask", "mask.tif"),
                ("labels", "labels.tif"),
                ("voxel_size_um", 8.139),
                ("voxel_size_um", np.nan),
                ("uuid", f"w058-on-{C}-8.139um.tifxyz"),
                ("uuid", f"w058-on-{B}-8.139um.tifxyz"),
                ("level", False),
                ("scrollphase", {"target_id": B, "masked": 1}),
                ("relinked", None),
                ("relinked", {"to_volume": C}),
                ("scale", [True, 1]),
                ("scale", [0, 0.05]),
            ]
        )
        for key, value in conflicts:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                carry_metadata({**plain, key: value}, self.bc)
        info = carry_metadata(
            {**plain, "volume_uuid": B, "level": 0, "voxel_size_um": 8.640}, self.bc
        )
        self.assertEqual(info["volume_id"], C)

    def test_preflight_leaves_no_partial_outputs(self):
        meta = dict(format="tifxyz", volume_id=B, scale=[0.05, 0.05])
        grid = self.b.reshape(1, 2, 3)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.tifxyz"
            for wrong in [
                grid.reshape(1, 3, 2),
                grid.reshape(2, 3),
                np.full_like(grid, -1),
                np.full_like(grid, np.nan),
                np.zeros_like(grid),
                np.empty((0, 2, 3)),
            ]:
                with self.assertRaises(ValueError):
                    carry_mesh(wrong, meta, self.bc, out)
                self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                carry_mesh(grid, dict(meta, bbox=[[0, 0, 0], [1, 1, 1]]), self.bc, out)
            with self.assertRaises(ValueError):
                carry_mesh(grid, meta, self.bc, Path(tmp) / f"x-on-{B}-8.64um.tifxyz")
            with patch.object(segments, "carry", return_value=np.zeros_like(grid)):
                with self.assertRaises(ValueError):
                    carry_mesh(grid, meta, self.bc, out)

            def fail_after_tiff(folder, *_):
                folder.mkdir()
                (folder / "x.tif").write_bytes(b"partial")
                raise OSError("writer interrupted")

            with patch.object(segments, "write", side_effect=fail_after_tiff):
                with self.assertRaises(OSError):
                    carry_mesh(grid, meta, self.bc, out)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_mesh_readback_and_existing_target(self):
        meta = dict(format="tifxyz", volume_id=B, scale=[0.05, 0.05])
        grid = np.concatenate([self.b, [[-1, -1, -1], [np.nan] * 3]]).reshape(2, 2, 3)
        untouched = grid.copy()
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / f"example-on-{C}-8.139um.tifxyz"
            saved = carry_mesh(grid, meta, self.bc, out)
            np.testing.assert_array_equal(grid, untouched)
            self.assertEqual(saved["volume_id"], C)
            self.assertEqual(saved["uuid"], out.name)
            result = np.stack(
                [tifffile.imread(out / f"{a}.tif") for a in "zyx"], axis=-1
            )
            np.testing.assert_allclose(result[0], self.c, atol=0.0006, rtol=0)
            np.testing.assert_array_equal(result[1], -1)
            with self.assertRaises(FileExistsError):
                carry_mesh(grid, meta, self.bc, out)
            second = carry_mesh(result, saved, self.cb, Path(tmp) / "back.tifxyz")
            self.assertEqual(second["volume_id"], B)


if __name__ == "__main__":
    unittest.main()
