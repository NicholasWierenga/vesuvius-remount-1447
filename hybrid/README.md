# PHerc. 1447 from the original survey to the remount

Use this optional command for **points, surface grids or CT crops that start on volume 20250521151220**. It exposes the [existing texture-study map](../texture-study/selection.py). HARMOS v2 moves each original position into the sharper reconstruction. The full `PHerc1447-sharp` field then moves it into the 99 keV remount. Both stages use native XYZ at level 0. The original commands and fitted parameters stay unchanged.

| Frame | Volume | Pitch | Use |
|---|---|---:|---|
| A | `20250521151220` | 8.640 µm | Original 116 keV input |
| B | `20261223155235` | 8.640 µm | Sharper reconstruction of the same acquisition |
| C | `20261223111419` | 8.139 µm | Separately mounted 99 keV output |

**Already on B?** Use the [existing sharp command](../USAGE.md). Feeding B into the A input repeats a correction. In a deliberate misuse check on 1,536 sites, the median displacement from the intended result was 39.95 C voxels in the largest XYZ component. An incorrect frame can still pass bounds and round-trip checks.

## Try a point

Run from the repository root with Python 3.12 and the [root requirements](../requirements.txt). This optional package runs from the source checkout because it uses the credited [local HARMOS helper](../reader/harmos.py). The fetch command gets only the 222,790-byte pinned transform. Skip it if the cache already has `harm1447.json`. Use fresh output paths. Point and mesh transfer run offline.

```sh
python -m pip install -r requirements.txt
python -m hybrid fetch --cache ../cache
python -m hybrid points hybrid/example.csv ../mapped.csv --source-id 20250521151220 --cache ../cache
python -m hybrid points ../mapped.csv ../roundtrip.csv --source-id 20261223111419 --cache ../cache
```

The example maps A (2917, 3173, 10776) to approximately C (5862.224, 5797.397, 10318.982). CSV columns `x,y,z` are required. Optional `id` is retained and `volume_id` is checked and updated. Every row must lie inside the source, intermediate and destination grids. A failed row rejects the batch. The inverse for C point lists is numerical. It must close in both B and C to within 0.0001 voxel per component. See [reverse checks and refusal codes](REVERSE.md). The reverse operation excludes near-axis estimates that can be ambiguous. A refusal identifies the input record and leaves the output unwritten.

For Python, `from hybrid import load` and call `model = load("../cache")`, then `b, c = model.stages([[2917, 3173, 10776]])` or `a = model.new_to_old(c)`. No surface normal or plane-specific correction enters the first stage. In particular, use HARMOS `to_new` despite the B-to-A filename. Use the direct B field for the second stage. Passing B to the model key `PHerc1447` would repeat A-to-B.

## Transfer a surface

```sh
python -m hybrid mesh ORIGINAL.tifxyz ../mapped.tifxyz --source-id 20250521151220 --cache ../cache
```

Replace the input with a known A directory. If metadata or a canonical filename identifies A, the source flag is optional. Conflicting frame tags, quarantined originals, unknown sidecars, ambiguous metadata and existing destinations are rejected by the [parent mesh checks](../scrollphase/mesh.py). The grid keeps its rows, columns and missing cells. Native output changes UV density by 8.139 / 8.640. Add `--common-raster` to preserve the original raster scale for pixel labels. Both modes write full C voxel coordinates.

A source `mask.tif` is a validity mask. Nonzero means present and every underlying mask pixel must be present for that vertex. The output mask is binary at grid resolution. Keep multiclass annotations and ignore labels separately. The `scrollphase.hybrid` field in `meta.json` records the stage IDs and transform digests. Retain the original files.

## Inspect the same region on CT

```sh
python -m hybrid crop ../pair --source-id 20250521151220 --origin 2905 3161 10764 --shape 24 24 24 --cache ../cache --fetch-blocks
```

Omit `--fetch-blocks` for local blocks only. Coordinates and sizes are XYZ. TIFF stacks are ZYX. The command leaves A unchanged, evaluates the forward route once per A voxel and interpolates C once. It never resamples an intermediate CT. Compare `source.tif` with `remount.tif` using `paired_valid.tif`. This mask requires positive source data, positive C interpolation neighbors at nonzero weights, and positions inside both empirical envelopes. `intermediate_in_envelope.tif` describes B geometry only. It does not establish tissue support. The center must be valid. The coordinate TIFFs contain the corresponding native C addresses.

The example had 13,814 of 13,824 valid positions and Pearson correlation .93152. For an intentionally adverse case, change the origin to `5769 3145 19153` and use a fresh output. It had 13,032 valid positions but correlation only .03263. It was picked from the weakest earlier A grid comparison, site 1339. Low local variation also limits this measurement. The dense 24³ check differs from the original sparse score.

## What the checks establish

The [published texture study](../texture-study/README.md) reports mean fixed-position bandpass correlation of .71492 for the hybrid and .71102 for the bundled A route on six grids. Replaying the measurements through this interface reproduced all 3,995,136 mapped sample positions and all 1,536 site scores exactly on the tested environment. **869 sites improved, 667 declined** and 191 declined by more than .01. The largest decline was on w058, ID 21821, from .55125 to .36312. At 962 sites the absolute difference was at most .01.

On the [separate profile test](../surface/README.md), 17 sites moved within half a C voxel of the local reference and 13 moved outside that threshold, leaving 56 outside versus 60 previously. Profiles measure one direction. Neither analysis proves anatomical accuracy, winding identity or legibility. This is a reproduction and extra accounting on previously scored sites. No new benchmark or model fitting was performed.

### Verify locally

```sh
python -m pytest -q tests hybrid
python reproduce_meshes.py --sources ../mirror --out ../standard --fetch
python -m hybrid.check_meshes --sources ../mirror --cache ../cache --out ../hybrid-check --reverse
```

The second command obtains the six pinned source meshes and runs the ordinary transfer. Skip it if those inputs already exist. The third verifies the hybrid against a direct evaluation of the two maps. All 291,464 XYZ triples matched at stored float32 precision, 117,360 holes were preserved and no additional opposing triangle pairs appeared among 286,150 complete cells. The original 34 opposing pairs remained. This is file and coordinate readback, without a native application trial.

If you already have a completed [texture-study replay](../texture-study/README.md#reproduce-on-cpu) with workspace `../texture-local`, use the following offline checks. A fresh full study needs several GB. The point-only check uses the selection stage alone.

```sh
python -m hybrid.check_points --cache ../texture-local/data --centers ../texture-local/evaluation/centers.npz
python -m hybrid.check_texture --cache ../texture-local/data --job ../texture-local/evaluation --ct ../texture-local/ct
```

Pass the same `--parent-data` and `--ink-chunks` CT cache paths to the last command if the original study used them. All 1,536 inverse checks passed the 0.0001-voxel forward tolerance. Set `PHERC1447_CACHE` for optional cached point and crop tests. Point and crop test fixtures can be prepared with the commands above. The CLI also uses that variable as a cache default, otherwise `data`.

AI agents implemented and tested this interface. [Credits, pinned sources and data terms](NOTICE.md). Keep generated inputs, masks, coordinates and CT stacks local and respect the noncommercial source terms.
