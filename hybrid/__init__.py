"""Optional PHerc. 1447 HARMOS point map followed by the sharp remount."""

import importlib.util
import json
import os
import uuid
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scrollphase import model as phase
from scrollphase.mesh import transfer_mesh

from .reverse import AXIS_RADIUS, EDGE, EXTRA, TOL, Refusal, checked, inverse_chunk

A, B, C = "20250521151220", "20261223155235", "20261223111419"
PARAM = "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"
HARMOS = "b95155b115e8734f158dc632a8ae637c946c3c74211edc85487aeed587b72e38"
HELPER = "47e36ab44ceb1c576ca88f2eaf59ce7f565381fc541c16cd11cd881b4e6d59b3"


def provenance():
    return {
        "route": [A, B, C],
        "first": "HARMOS v2 point",
        "second": "PHerc1447-sharp",
        "harmos_sha256": HARMOS,
        "parameters_sha256": PARAM,
        "coordinates": "Native XYZ voxel centers, level 0",
        "inverse_max_abs_voxels": TOL,
        "inverse_exclusion_A_xy_radius": AXIS_RADIUS,
        "inverse_extra_steps": EXTRA,
        "inverse_C_reprojection_edge": EDGE,
    }


def checked_harmos(content):
    if sha256(content).hexdigest() != HARMOS:
        raise ValueError("Expected the pinned PHerc. 1447 HARMOS JSON. Use the fetch command.")
    return content


def fetch(cache):
    """Fetch only the pinned transform. Never import downloaded Python."""
    import requests
    from scrollphase.compare import EXTERNAL

    path = Path(cache) / "harm1447.json"
    if path.exists():
        checked_harmos(path.read_bytes())
        return path
    url, expected = EXTERNAL[path.name]
    if expected != HARMOS:
        raise ValueError("Incompatible HARMOS source pin")
    with requests.get(url, timeout=(10, 45), stream=True, allow_redirects=False) as response:
        response.raise_for_status()
        data = checked_harmos(response.raw.read(222791, decode_content=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return path


def load(cache):
    """Offline. Use the pinned local helper already credited in reader/NOTICE.md."""
    path = Path(cache) / "harm1447.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m hybrid fetch --cache CACHE.")
    checked_harmos(path.read_bytes())
    if sha256(phase.PARAMETERS.read_bytes()).hexdigest() != PARAM:
        raise ValueError("Different Remount calibration")
    helper = Path(phase.__file__).resolve().parents[1] / "reader" / "harmos.py"
    if sha256(helper.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != HELPER:
        raise ValueError("Use the matching reader/harmos.py in this checkout")
    spec = importlib.util.spec_from_file_location("_hybrid_harmos", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Hybrid(module.Transform(path), phase.load_model("PHerc1447-sharp"))


def _xyz(x, frame, count=None):
    return checked(x, phase.SHAPES[frame], {A: "A", B: "B", C: "C"}[frame], count)


class Hybrid:
    scroll = "PHerc1447"
    old_id, new_id = A, C
    old_shape, new_shape = phase.SHAPES[A], phase.SHAPES[C]
    old_um, new_um = 8.640, 8.139
    scale_ratio = new_um / old_um

    def __init__(self, harmos, sharp):
        if (sharp.old_id, sharp.new_id, sharp.recon) != (B, C, None):
            raise ValueError("The second step must accept the sharp reconstruction B")
        self._h, self._sharp = harmos, sharp

    def stages(self, xyz):
        """Return the intermediate B and destination C positions. No sheet normals."""
        a = _xyz(xyz, A)
        b, c = np.empty_like(a), np.empty_like(a)
        for i in range(0, len(a), 32768):
            s = slice(i, i + 32768)
            try:
                b[s] = _xyz(self._h.to_new(a[s], "point", None), B, len(a[s]))
                c[s] = _xyz(self._sharp.old_to_new(b[s], corrected=True), C, len(a[s]))
            except Refusal as exc:
                raise Refusal(exc.code, i + exc.index, exc.detail) from None
        return b, c

    def old_to_new(self, xyz, *, corrected=True):
        if corrected is not True:
            raise ValueError("Hybrid requires the full corrected map")
        return self.stages(xyz)[1]

    def new_to_old(self, xyz, *, corrected=True):
        """Numerical inverse for point lists. Reject a batch that fails either cycle."""
        if corrected is not True:
            raise ValueError("Hybrid requires the full corrected map")
        c = _xyz(xyz, C)
        a = np.empty_like(c)
        for i in range(0, len(c), 8192):
            s = slice(i, i + 8192)
            try:
                a[s] = inverse_chunk(self, c[s], phase.SHAPES[B])
            except Refusal as exc:
                raise Refusal(exc.code, i + exc.index, exc.detail) from None
        return a


def points(model, source, destination, *, source_id):
    from .point_csv import convert

    info = convert(model, source, destination, source_id)
    return dict(info, hybrid=provenance(), direction="A to C" if source_id == A else "C to A")


def mesh(model, source, destination, *, source_id=None, common_raster=False):
    """Use the existing quarantine, mask and scale rules and record both stages."""
    src, dst = Path(source), Path(destination)
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    if src.resolve() in dst.resolve().parents:
        raise ValueError("Output must be outside the source mesh")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as temp:
        stage = Path(temp) / dst.name
        info = transfer_mesh(model, src, stage, source_id=source_id, common_raster=common_raster)
        meta = stage / "meta.json"
        doc = json.loads(meta.read_bytes())
        info["hybrid"] = provenance()
        doc["scrollphase"] = info
        doc["uuid"] = str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(info, sort_keys=True)))
        meta.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf8")
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        stage.rename(dst)
    return info
