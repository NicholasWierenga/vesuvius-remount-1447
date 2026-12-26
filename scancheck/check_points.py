"""Map native A XYZ sample centers to C with explicit geometric validity flags.

Input: a local numeric NPY with shape (...,3), XYZ. The output is a new
local NPZ. Invalid input positions stay NaN. No CT data or fit updates.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from native_scrollread import load_native
from scrollread_oracle import A_SHAPE_XYZ, C_SHAPE_XYZ, inside_xyz


def inspect(model, xyz, valid=None):
    a = np.asarray(xyz)
    if a.ndim < 1 or a.shape[-1] != 3 or a.dtype.kind not in "fiu":
        raise ValueError("Expected a real XYZ array")
    valid_source = inside_xyz(a, A_SHAPE_XYZ)
    if valid is not None:
        mask = np.asarray(valid)
        if mask.shape != valid_source.shape or mask.dtype != bool:
            raise ValueError("Expected a matching boolean mask")
        valid_source = valid_source & mask
    y = model.forward_xyz(a, valid=valid_source)
    inside = inside_xyz(y, C_SHAPE_XYZ)
    flags = model.flags_xyz(a, valid=valid_source)
    return {
        "xyz": y,
        "source_valid": valid_source,
        "target_in_bounds": inside,
        "outside_lattice": (flags & 1) != 0,
        "any_zero_node": (flags & 2) != 0,
        "only_zero_nodes": (flags & 4) != 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--xyz", type=Path, required=True)
    p.add_argument("--mask", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    model = load_native(a.source, a.fit, expected_sha256=a.sha256.lower())
    data = inspect(
        model,
        np.load(a.xyz, allow_pickle=False),
        None if a.mask is None else np.load(a.mask, allow_pickle=False),
    )
    with a.output.open("xb") as f:
        np.savez(f, **data)
    print(
        json.dumps(
            {
                "positions": int(data["source_valid"].size),
                **{k: int(v.sum()) for k, v in data.items() if k != "xyz"},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
