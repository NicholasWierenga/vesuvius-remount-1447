# PHerc. 841 surface-grid transfer

**The frozen predictor did not improve the surface texture comparison against either full nonlinear reference map.** It lost three previously supported centers and gained none at both F0 and F2. Retain the original mesh and compare any export independently. Coordinate reproduction alone cannot establish better registration.

## Prepare the public geometry

From `pherc841/`, the default cache is `cache/pherc841`. Set `PHERC841_CACHE` to use an external directory. Registration records go under `records/` and coordinate meshes under `meshes/`. A separate `PHERC841_MESH_CACHE` overrides the mesh location. An explicit `--cache` selects the mesh directory directly.

```sh
python assessment/prepare841.py --fetch
python -m surfaces.grids.grid841 --fetch --cache MESH_CACHE
python -m surfaces.grids.grid841 --cache MESH_CACHE
```

Replace `MESH_CACHE` with the actual folder and choose private paths outside the repository for `OUT_R2`, `OUT_ATLAS` and `REPORT_DIR`. Fetching is opt-in. The [manifest](manifest.csv) pins 18 coordinate TIFFs, six metadata files and three array headers totaling 3,630,936 bytes. No image chunks are needed. See the package data notices for credits and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms for the [public source](https://scrollprize.org/data_browser/PHerc0841).

## Export the named maps

Use a separate, new output directory for each invocation. These commands require the trusted local helpers and their prepared records.

```sh
python -m surfaces.grids.deploy --segment 20260220213127-w00 --transform full-r2 --helper-dir assessment --cache MESH_CACHE --batch 2048 --out OUT_R2
python -m surfaces.grids.deploy --segment 20260220213127-w00 --transform atlas-297 --helper-dir assessment --cache MESH_CACHE --batch 2048 --out OUT_ATLAS
python -m surfaces.grids.mapping_report REPORT_DIR --helper-dir assessment --cache MESH_CACHE
```

From inside `surfaces/`, use the module prefix `grids.` instead of `surfaces.grids.` and the helper path `../assessment`. The two names select the full nonlinear R2 transform and ericnyt’s 297-landmark transform. The geometric report also includes three affine controls. It reports movement relative to R2 in micrometers. The signed normal follows increasing column crossed with increasing row. Transverse displacement is the tangential magnitude. Its direction convention carries no anatomical meaning.

| Exact segment ID | Rows × columns | Original vertices | Holes | Published F2 centers |
|---|---:|---:|---:|---:|
| 20260220213127-w00 | 211 × 238 | 36,829 | 13,389 | 36,289 |
| 20260220214732-auto_grown_20260220144552896 | 232 × 236 | 37,027 | 17,725 | 36,455 |
| 20260221022814-auto_grown_20260220174252405 | 188 × 245 | 34,875 | 11,185 | 34,875 |

Each original [row, column] stores native XYZ voxel coordinates. The 9.366 µm survey and 2.403 µm fine `-t2` grids have identical UV layouts. A missing vertex is exactly (−1,−1,−1). Retain genuine negative Z values. Of 108,731 vertices, 1,104 lie outside F0 and a further eight fall outside the F2 center bounds. Convert valid positions by `F2 = (F0 + 0.5) / 4 - 0.5`. One F2 pixel spans 9.612 µm. R2 reproduces every published fine coordinate at stored float32 precision, so those coordinates cannot independently validate R2.

## Checked export of an already loaded predictor

Run from `pherc841/` with the released predictor and prepared parameters. Replace `PARAMETER_FILE`, `MESH_CACHE` and `NEW_OUTPUT` with local paths. The model may also be passed to `mapping_report(model=model, prior_dir="assessment", cache=...)` for geometric diagnostics.

```python
from pathlib import Path
from hashlib import sha256
from model841 import load_model
from surfaces.grids.checked_export import FrameDeclaration, checked_export
from surfaces.grids.transfer841 import read_tifxyz

parameters = Path("PARAMETER_FILE")
model = load_model(parameters)
frame = FrameDeclaration(
    source_id="20250821151531", target_id="20260319124803",
    source_level=0, target_level=0, source_order="XYZ", target_order="XYZ",
    source_units="voxel", target_units="voxel",
    source_pitch_um=9.366, target_pitch_um=2.403,
)
out = Path("NEW_OUTPUT")
report, checks = checked_export(
    "20260220213127-w00", out, model=model,
    model_id=sha256(parameters.read_bytes()).hexdigest(),
    declaration=frame, cache=Path("MESH_CACHE"), helper_dir=Path("assessment"),
    source_domain=None, batch=2048,
)
xyz, metadata = read_tifxyz(out / "raw.tifxyz")
```

This check applies only to maps expected to be near R2. It requires finite N×3 native F0 predictions, valid orientation, noncollapsed edges, complete central stencils and some supported centers. It checks 330 public fit landmarks and all mapped vertices for median shifts above 10 F2 pixels. Those landmarks were used in fitting. Passing this check does not establish accuracy. Stop on an `UnsupportedTransform` and verify direction, axes, scale and domain. Never bypass the checks to make an unsupported transform appear valid.

`source_domain=None` declares all in-field D0 vertices eligible. A boolean UV mask restricts the source domain. The predictor’s continuous residual weight is distinct from coordinate support. A zero weight returns the underlying prior and does not mean a missing vertex.

## Keep the output files together

- `raw.tifxyz/` retains all mapped F0 positions, including out-of-field values. `supported.tifxyz/` masks unsupported centers separately. Both use the original UV layout with sampling scale 0.05 × 2.403 / 9.366. The scale does not multiply the stored XYZ coordinates.
- `support.npz` retains the source D0 values, unrounded and stored F0 coordinates, and separate masks. Reason bits 1, 2, 4, 8, 16 and 32 indicate original hole, outside D0, source exclusion, outside F0, outside F2 and rounding across a support boundary, respectively. Zero means supported center only. Test any sampling window separately.
- `transfer.json` records source IDs, counts and hashes. Checked exports also include `plausibility.json`. The writer verifies file readback. No application import or automatic correction is implied.

## Offline tests

Use `python -m pytest -q surfaces/grids` from `pherc841/`. Optional real-grid tests use `PHERC841_MESH_CACHE` or `PHERC841_CACHE/meshes` and prepared registration records. Set `PHERC841_HELPER_DIR` for an alternative helper directory. Set `PHERC841_PARAMETERS` to the frozen parameter file to enable the first-segment predictor check, and optionally `PHERC841_MODEL_DIR` to the trusted predictor folder. Tests do not download inputs.
