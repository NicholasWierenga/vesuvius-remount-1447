"""Transfer one public PHerc. 841 survey grid to full-resolution fine XYZ.

Reads local coordinate meshes and transformation metadata only. Supply a
trusted helper directory containing the registration project's Python files.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import grid841 as grid
    from .transfer841 import transfer, write_transfer
else:
    import grid841 as grid
    from transfer841 import transfer, write_transfer

R2_HASH = "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
ATLAS_HASH = "eddfc555c4e82721d8a82dcf7bf5595dfa245cb76a252c99d3f03d984d58b27b"


@dataclass(frozen=True, eq=False)
class Survey:
    segment: str
    d0: np.ndarray
    d_valid: np.ndarray
    d_in_bounds: np.ndarray


def load_survey(segment, cache):
    """Read only the source mesh and the three registered shape headers."""
    if segment not in grid.SEGMENTS:
        raise ValueError("Expected an exact PHerc. 841 segment directory name")
    specs = grid.manifest()
    for key, shape in grid.SHAPES.items():
        header = json.loads(grid._read(cache, specs[key+".zarray"]))
        if tuple(header["shape"]) != shape:
            raise ValueError(f"Unexpected {key} shape")
    xyz, valid = grid._mesh(cache, specs, segment, "D0")
    bounds = grid.in_bounds(xyz, grid.D0_SHAPE_ZYX)
    bounds.setflags(write=False)
    return Survey(segment, xyz, valid, bounds)


def _module(name, folder):
    path = folder / (name+".py")
    if not path.is_file():
        raise FileNotFoundError(path)
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != path.resolve():
        raise ValueError(f"Already loaded {name} from a different helper directory")
    return module


def reference_transform(transform, helper_dir):
    """Get one full nonlinear D0-to-F0 map and its source identifier."""
    folder = Path(helper_dir).resolve()
    if transform not in ("full-r2", "atlas-297"):
        raise ValueError("Select full-r2 or atlas-297")
    sys.path.insert(0, str(folder))
    try:
        pair = _module("pair841", folder)
        if (pair.D, pair.F, pair.MAP_SHA) != (grid.D_ID, grid.F_ID, R2_HASH):
            raise ValueError("Unexpected survey, destination or R2 map")
        if transform == "full-r2":
            return pair.prior, f"full-r2 D0-to-F0 sha256={R2_HASH}"
        controls = _module("controls841", folder)
        if controls.FILES.get("ericnyt_transform.json") != ATLAS_HASH:
            raise ValueError("Unexpected atlas transformation")
        return (lambda xyz: controls.evaluate(controls.ATLAS, xyz, inverse=False),
                f"atlas-297 D0-to-F0 sha256={ATLAS_HASH}")
    finally:
        sys.path.pop(0)


def _deploy(segment, forward, out, cache, identifier, batch, domain):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {out}")
    survey = load_survey(segment, cache)
    result = transfer(survey, forward, batch=batch, source_domain=domain)
    return write_transfer(result, out, transform_id=identifier, support_copy=True)


def deploy_reference(segment, out, *, transform, cache, helper_dir, batch=2048):
    """Run exactly one named full nonlinear map without loading target meshes."""
    forward, identifier = reference_transform(transform, helper_dir)
    return _deploy(segment, forward, out, cache, identifier, batch, None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", choices=grid.SEGMENTS, required=True)
    parser.add_argument("--transform", choices=("full-r2", "atlas-297"), required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Local mesh cache")
    parser.add_argument("--helper-dir", type=Path, required=True, help="Trusted registration helpers")
    parser.add_argument("--out", type=Path, required=True, help="New output folder")
    parser.add_argument("--batch", type=int, default=2048, help="1 to 65536 nodes per call")
    args = parser.parse_args(argv)
    try:
        report = deploy_reference(**vars(args))
    except (OSError, ValueError, ImportError) as e:
        parser.exit(1, f"Transfer failed. {e}\n")
    counts = {k:report[k] for k in ("segment","transform","native_grid_hw","holes","mapped",
                                    "negative_z","outside_f0","outside_f2","supported")}
    print(json.dumps(counts, indent=2))
    print(f"Wrote and read back raw.tifxyz and supported.tifxyz in {args.out}")
    print("Center bounds only. Retain support.npz and transfer.json with both grids.")


if __name__=="__main__":
    main()

