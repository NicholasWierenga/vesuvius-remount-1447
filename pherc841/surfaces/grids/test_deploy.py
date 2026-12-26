"""Offline integration tests. No image values, fitted model files or downloads."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

if __package__:
    from . import deploy
    from ._offline_test import helpers as _helpers
    from . import grid841 as grid
    from .transfer841 import read_tifxyz, SCALE_F
else:
    import deploy
    from _offline_test import helpers as _helpers
    import grid841 as grid
    from transfer841 import read_tifxyz, SCALE_F

SEGMENT = "20260220213127-w00"


@pytest.fixture
def survey_only(tmp_path):
    source = grid.configured_cache()
    if source is None:
        pytest.skip("Set PHERC841_MESH_CACHE to a verified local mesh cache")
    cache = tmp_path/"source"
    if not (source/SEGMENT/"D0"/"x.tif").exists():
        pytest.skip("Set PHERC841_MESH_CACHE to the local mesh cache")
    subset = [k for k in grid.manifest() if k.endswith(".zarray") or k.startswith(SEGMENT+"/D0/")]
    assert len(subset) == 7
    for k in subset:
        dst = cache/k
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/k,dst)
    return cache


def fingerprints(path):
    return {p.relative_to(path).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("transform,key", [("full-r2","official"),("atlas-297","atlas")])
def test_real_segment(survey_only, tmp_path, transform, key):
    helpers = _helpers()
    out = tmp_path/"export"
    before = fingerprints(survey_only)
    assert not (survey_only/SEGMENT/"F0").exists()
    argv = ["--segment", SEGMENT, "--cache", str(survey_only),
            "--transform", transform, "--helper-dir", str(helpers), "--batch", "1536",
            "--out", str(out)]
    deploy.main(argv)
    source = deploy.load_survey(SEGMENT, survey_only)
    report = json.loads((out/"transfer.json").read_text())
    raw, meta = read_tifxyz(out/"raw.tifxyz")
    view, _ = read_tifxyz(out/"supported.tifxyz")
    assert raw.shape == view.shape == (211,238,3)
    assert report["transform"].startswith(transform+" D0-to-F0 ")
    assert meta["scale"] == [SCALE_F]*2
    assert (report["mapped"],report["holes"],report["negative_z"]) == (36829,13389,536)
    assert report["outside_f2"] == 540 and report["supported"] == 36289
    assert (raw[~source.d_valid] == -1).all()
    # Compare the CLI to the shared control function, with a different batch size.
    deploy.reference_transform("atlas-297", helpers)
    import controls841
    check = controls841.predictions(source.d0[source.d_valid].astype(float))[key]
    assert np.array_equal(raw[source.d_valid], check.astype(np.float32))
    with np.load(out/"support.npz", allow_pickle=False) as z:
        assert z["d0"].tobytes() == source.d0.tobytes()
        assert np.array_equal(z["reason"]==0, z["support"])
        assert np.array_equal(grid.valid_xyz(view), z["support"])
        assert np.array_equal(z["reason"]&1, ~source.d_valid)
        assert np.array_equal(view[z["support"]], raw[z["support"]])
        assert np.allclose(z["f0_unrounded"][source.d_valid], check, rtol=0, atol=1e-9)
    generated = fingerprints(out)
    assert all(generated[k]==v for k,v in report["sha256"].items())
    with pytest.raises(SystemExit) as caught:
        deploy.main(argv)
    assert caught.value.code == 1
    assert fingerprints(out) == generated
    assert fingerprints(survey_only) == before
