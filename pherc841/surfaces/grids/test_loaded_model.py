"""Optional offline smoke test for a caller-supplied, trusted frozen predictor."""
from hashlib import sha256
import importlib
import os
from pathlib import Path

import numpy as np
import pytest

from . import grid841 as grid
from ._offline_test import helpers
from .checked_export import FrameDeclaration, checked_export
from .deploy import load_survey
from .transfer841 import read_tifxyz


def test_loaded_first_segment(tmp_path, monkeypatch):
    params = os.environ.get("PHERC841_PARAMETERS")
    if not params:
        pytest.skip("Set PHERC841_PARAMETERS to the prepared parameter file to run this check")
    cache = grid.configured_cache()
    if cache is None or not (cache/"D0.zarray").is_file():
        pytest.skip("Set PHERC841_MESH_CACHE to the verified local mesh cache")
    helper_dir = helpers()
    package = Path(__file__).resolve().parents[2]
    model_dir = Path(os.environ.get("PHERC841_MODEL_DIR", package)).expanduser().resolve()
    parameters = Path(params).expanduser().resolve()
    model_id = sha256(parameters.read_bytes()).hexdigest()
    monkeypatch.syspath_prepend(str(model_dir))
    module = importlib.import_module("model841")
    assert Path(module.__file__).resolve() == model_dir / "model841.py"
    model = module.load_model(parameters)
    segment = grid.SEGMENTS[0]
    source = load_survey(segment, cache)
    declaration = FrameDeclaration(
        source_id="20250821151531", target_id="20260319124803",
        source_level=0, target_level=0, source_order="XYZ", target_order="XYZ",
        source_units="voxel", target_units="voxel", source_pitch_um=9.366, target_pitch_um=2.403,
    )
    out = tmp_path / "checked"
    report, check = checked_export(
        segment, out, model=model, model_id=model_id, declaration=declaration,
        cache=cache, helper_dir=helper_dir, source_domain=None, batch=1009,
    )
    assert check["landmarks"]["count"] == 330
    assert report["mapped"] == int(source.d_valid.sum())
    raw, _ = read_tifxyz(out / "raw.tifxyz")
    supported, _ = read_tifxyz(out / "supported.tifxyz")
    xyz = source.d0[source.d_valid].astype(np.float64)
    reference = np.concatenate([model.forward(xyz[i:i+757]) for i in range(0, len(xyz), 757)])
    assert np.array_equal(raw[source.d_valid], reference.astype(np.float32))
    assert (raw[~source.d_valid] == -1).all()
    with np.load(out / "support.npz", allow_pickle=False) as side:
        assert side["d0"].tobytes() == source.d0.tobytes()
        assert np.array_equal(side["support"], grid.valid_xyz(supported))
        assert np.array_equal(~source.d_valid, (side["reason"] & 1) != 0)
        assert not side["support"][source.d_valid & (raw[..., 2] < 0)].any()
        assert np.allclose(side["f0_unrounded"][source.d_valid], reference, atol=1e-8, rtol=0)
