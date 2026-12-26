"""Optional offline compatibility test using 21 public S3 mesh directories.

Set SCROLLPHASE_MESH_SAMPLES to a local mirror of the bucket paths. No download
is attempted. This checks I/O, not fitted alignment accuracy.
"""

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from scrollphase.mesh import transfer_mesh


_SAMPLES = Path(
    os.environ.get("SCROLLPHASE_MESH_SAMPLES", Path(__file__).resolve().parents[1] / "samples")
)
_VOLUMES = {
    "PHerc1447": ("20250521151220", (24297, 8343, 8343), "20261223155235", (24298, 8343, 8343)),
    "PHerc0343": ("20250521140437", (17998, 8595, 8595), "20261223155043", (17999, 8595, 8595)),
    "PHerc0343P": ("20250521134555", (5398, 5057, 5057), "20261223151716", (5398, 5057, 5057)),
    "PHerc0009B": ("20250521125136", (9598, 7837, 7837), "20261223152530", (9597, 7837, 7837)),
}


@pytest.mark.skipif(not _SAMPLES.is_dir(), reason="Optional public mesh sample directory is absent")
def test_real_meshes(tmp_path):
    accepted = quarantined = count = 0
    identifiers = set()
    for scroll, (old, shape, new, shape_new) in _VOLUMES.items():
        model = SimpleNamespace(
            scroll=scroll,
            old_id=old,
            new_id=new,
            old_um=8.64,
            new_um=8.64,
            old_shape=shape,
            new_shape=shape_new,
            old_to_new=lambda xyz, *, corrected: xyz,
        )
        for path in (_SAMPLES / scroll / "segments").glob(f"*/mesh/*-on-{old}-8.64um.tifxyz"):
            out = tmp_path / str(accepted)
            if scroll == "PHerc1447" and path.name.startswith(("20250502", "20251105")):
                with pytest.raises(ValueError, match="Quarantined"):
                    transfer_mesh(model, path, out)
                renamed = shutil.copytree(path, tmp_path / f"renamed{quarantined}")
                with pytest.raises(ValueError, match="Quarantined"):
                    transfer_mesh(model, renamed, out, source_id=old)
                assert not out.exists()
                quarantined += 1
                continue
            report = transfer_mesh(model, path, out)
            for axis in "xyz":
                a, b = [tifffile.imread(p / f"{axis}.tif") for p in (path, out)]
                assert a.dtype == b.dtype == np.float32 and a.shape == b.shape
                assert a.tobytes() == b.tobytes()
            src, dst = [json.loads((p / "meta.json").read_text()) for p in (path, out)]
            assert src["bbox"] == dst["bbox"] and src["scale"] == dst["scale"]
            assert report["source_xyz_sha256"] == report["target_xyz_sha256"]
            identifiers.add(dst["uuid"])
            count += report["valid"]
            accepted += 1
    assert quarantined == 12 and len(identifiers) == accepted == 9
    assert count == 399148
