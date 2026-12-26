# Carry a PHerc. 1447 mesh with scroll-relink

Existing [scroll-relink](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) Python workflows can use the frozen direct map by changing how they obtain the transform. The adapter returns an actual upstream `Bend`. The consumer's `segments.carry`, `segments.render`, `check.three_views` and `segments.write` run unchanged. No runtime patch, new fit or extra coefficient file is required.

The two source frames here are **B**, the sharper 116 keV reconstruction `20261223155235` at 8.640 µm, and **C**, the 99 keV remount `20261223111419` at 8.139 µm. The older 116 keV frame `20250521151220` requires a separate correction and is rejected by this adapter.

## Use in an existing pipeline

Use Python 3.12 or later and keep the registration checkout on the Python path. The optional consumer was tested at [commit 8f84ca9](https://github.com/milosontheGIT/scroll-relink/commit/8f84ca91150cd7cf9eed69a6edddf4a14f742add). It can be installed in an isolated environment alongside the registration package.

```sh
python -m pip install "scroll-relink @ git+https://github.com/milosontheGIT/scroll-relink.git@8f84ca91150cd7cf9eed69a6edddf4a14f742add"
```

From the registration checkout, this complete example uses two real B coordinates. Input and output are level-zero **ZYX** in the order expected by scroll-relink.

```python
import numpy as np
from scroll_relink import segments
from interop.relink import B, C, for_carry

points_b = np.array([[10018., 3627., 6236.], [13410., 3878., 1705.]])
bc = for_carry(B, C)
points_c = segments.carry(points_b, bc)
points_b_again = segments.carry(points_c, for_carry(C, B))
np.testing.assert_allclose(points_b_again, points_b, rtol=0, atol=2e-5)
```

The first C point should be about **[9566.1395, 5356.0204, 2331.5494]** in ZYX. A mesh uses the same call with shape row × column × 3. The object's `backward` method is B → C for this example because upstream defines a transform from moving volume to fixed volume, while its [carry function](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/segments.py#L60-L65) sends fixed-volume points to the moving volume. Thus `bc.forward(points_c)` returns points in B. Prefer `segments.carry` with explicit source and target IDs.

For an existing plain mesh in B with `points_zyx` and `meta`, use the checked mesh wrapper. Choose a new directory whose parent already exists.

```python
from pathlib import Path
from interop.relink import carry_mesh

out = Path("my-trace-on-20261223111419-8.139um.tifxyz")
saved_meta = carry_mesh(points_zyx, meta, bc, out)
```

This writer path preserves scroll-relink's **common UV raster**. The grid dimensions, holes and stored scale stay fixed so an existing UV pixel refers to the same grid position. For output at the new native physical pixel pitch, use ScrollPhase's native mesh command. The upstream writer rebuilds the bounding box and UUID. It treats nonpositive Z as missing. Use this example only with interior coordinates, plain XYZ planes and no separate mask or sidecars. No annotations, appearance data or arbitrary metadata are copied. The adapter accepts entirely NaN or entirely −1 triples as holes and returns NaN holes to the host. It rejects partial holes, nonfinite coordinates, out-of-bounds results and unsupported frame pairs. Array bounds alone cannot confirm papyrus support.

### Before writing

Supply a row × column × 3 numeric array with valid positive Z or explicit holes. The mesh must have at least one valid vertex. A declared volume ID, levels, pitch, bounding box and any recognized volume in the UUID must agree. For a volume hint in the output folder name use the complete `-on-VOLUME-PITCHum.tifxyz` suffix. Plain names without `-on-` are also allowed.

`carry_mesh` checks shape and placement, invokes the upstream writer in a temporary directory, reads the four files back, and only then installs the completed directory. It rejects mask declarations and unrecognized fields. Inspect the source directory yourself for undeclared masks and sidecars because an in-memory array cannot identify them. The lower-level `segments.carry` and `segments.write` calls are upstream operations without these checks. An all-hole write through the upstream function alone can leave partial output.

## What was actually tested

The [replay record](replay.json) contains module, archive, model and decoded block hashes, measurements for every direction and mesh, and hashes of the rendered test windows. The pinned public consumer ran from an unmodified private checkout. The adapter was the only change to transform construction. The CT reader supplied local boxes through the consumer's ordinary `level.read` interface. A second replay with network connections disabled reproduced all non-timing measurements.

| Test | B → C | C → B |
|---|---:|---:|
| Public input grids | 6 | 6 |
| Valid vertices / holes | 291,464 / 117,360 | 291,464 / 117,360 |
| Maximum difference from direct ScrollPhase evaluation | 0 | 0 |
| Maximum floating-point round trip, source voxels | <0.00000130 | <0.00000140 |
| Maximum round trip after writing and reloading float32, source voxels | <0.000561 | <0.000609 |
| Time in the six carry calls, cached run | 0.37 s | 1.36 s |

The real inputs came from the published [B mesh archive](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/segments/PHerc1447-on-20261223155235-part1.zip) and [C mesh archive](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/segments/PHerc1447-on-20261223111419-part1.zip). Each direction starts with its own upstream grid. The replay uses the three July grids and windings w058, w060 and w062. It excludes the eleven wrong-frame May traces and the broken debug trace. These inputs were themselves carried from earlier surfaces. The test checks preservation of the supplied map and grid conventions. It cannot validate the upstream placement or recover an incorrect trace.

On the 319 accepted evaluation and 175 accepted reserve points, the consumer reproduced all recorded B → C distances exactly. The evaluation and reserve medians remained 0.203 and 0.212 C voxels. Reverse evaluation at the independently matched C inputs agreed exactly with direct numerical inversion. These are compatibility checks on existing measurements.

**Downstream rendering.** The upstream [three-view check](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/check.py#L45-L55) selected its own central window on w058, upsampled the surface, called the adapter through its normal carry path and rendered one layer on each grid. With a requested width of 64, the actual B → C window was 61 × 61 with 3,721 positive pairs and Pearson r = 0.9082. The C → B window was 64 × 64 with 4,096 positive pairs and r = 0.9057. The untransformed controls fell entirely in masked regions, leaving correlation undefined in both directions. One small window and a missing control cannot establish an accuracy improvement.

**Cost.** The two archives occupied 9.51 MB. The 32 level-zero block addresses, including 16 masked blocks, required 2.80 MB of private cache including indices and headers. The twelve output grids took about 5.8 MB. The complete cached replay took about 13 seconds with two numerical threads on the test machine. The normal carry call requires only the existing 7.51 MB of model parameters plus the two Python packages. The optional `Bend.round_trip()` reads the original 4,429 calibration pairs from the registration checkout. Pass `calibration=path` to `for_carry` if the logs live elsewhere.

## Reproduce

The optional checks can be run from the registration root. Give the full replay a fresh output directory. The first command requires no data download. The second explicitly allows fetching the two pinned archives and the small set of public CT blocks. Omit `--fetch` to use an existing cache offline.

```sh
python interop/check_api.py -v
python interop/replay.py --repo . --archives ../external/meshes --cache ../external/data --out ../external/replay --fetch
```

The output contains the twelve transferred user grids and a new `replay.json`. Elapsed time varies with hardware. Optional code and input archives belong outside the release. The test used NumPy 2.5.5, SciPy 1.18.1, tifffile 2026.12.12, vc-delta3d 0.3.2 and scroll-relink 0.1.0 at the revision above.

## Why the API is the compatibility boundary

The [Villa 1.3 schema](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/transform_schema.json#L120-L151), [ckchmod reader](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/transfer.py#L20-L38) and [scroll-relink file path](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/bend.py#L125-L146) represent a radial spline using the −r kernel. The [HARMOS reader](https://github.com/AndreasHad04/vctomo-align/blob/a257f104a8124a20679e09ee5203cf07704103d5/align.py) also supports its own reconstruction-specific fine field. The [vc_reader affine interface](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/README.md) and [renderer affine path](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp) cannot retain this map's cubic displacement using only its matrix.

The [Bend API](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/bend.py#L75-L99) accepts callable residuals. The adapter evaluates the original cubic lattice or its numerical inverse and subtracts precisely the ZYX affine term that Bend adds. No landmarks are refit. This is an in-memory Python integration. The file-based scroll-relink CLI still expects its own transform files. The adapter rejects export through the radial-spline JSON writer. Extracting only the matrix would discard the local field.

**Credit.** The scroll-relink authors, [MIT code license](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/LICENSE), supplied the external software and carried grids. The [upstream data terms](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/README.md#licences) apply separately. Original scans and surfaces derive from Giorgio Angelotti et al., Vesuvius Challenge, *CT Scans of Herculaneum Papyri* (2026), with the Biblioteca Nazionale di Napoli, Officina dei Papiri Ercolanesi, ESRF and the tracing contributors. [Data credits](https://scrollprize.org/data#how-to-cite) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes comprise B ↔ C coordinate transfer, metadata updates, local CT resampling and summary statistics. No third-party code, mesh archive or CT stack is distributed in this directory.
