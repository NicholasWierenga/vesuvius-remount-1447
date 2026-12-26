# PHerc. 1447 mesh transfer checks

Six published grids were carried from the [original scan](https://scrollprize.org/data_browser/PHerc1447) through its sharper reconstruction to the 99 keV remount. These are **geometry checks**. They measure what changes when coordinates are mapped, stored and read again. They cannot establish that the source trace follows a single sheet or that the remount is registered accurately to the CT.

| Source segment | Valid vertices | Holes | Four-corner cells | Native render rows × columns | Flagged cells before / after |
|---|---:|---:|---:|---:|---:|
| 20250702235910 | 14,336 | 9,802 | 13,658 | 3,163 × 3,439 | 0 / 0 |
| 20250703025628 | 23,834 | 19,831 | 22,859 | 4,352 × 4,522 | 0 / 0 |
| 20250703034159 | 26,908 | 20,333 | 25,634 | 3,843 × 5,541 | 0 / 0 |
| 20260928183143 · w058 | 72,034 | 20,482 | 71,274 | 4,862 × 8,577 | 3 / 3 |
| 20260928183144 · w060 | 75,181 | 21,839 | 74,395 | 4,904 × 8,917 | 25 / 25 |
| 20260928183145 · w062 | 79,171 | 25,073 | 78,330 | 5,053 × 9,299 | 6 / 6 |
| **Total** | **291,464** | **117,360** | **286,150** | | **34 / 34** |

The 11 May surfaces with [reported placement errors](https://github.com/Mickey123123/vesuvius-mesh-rescue) and the [broken debug surface](https://github.com/ScrollPrize/villa/issues/1964) are excluded. Existing [trace issues on w058](https://github.com/ScrollPrize/villa/issues/3076) may persist. Several grids overlap. The counts describe stored samples, not independent or additive papyrus area.

## Frames and I/O

| Stage | Level-zero volume | Native pitch | Dimensions Z × Y × X |
|---|---|---:|---:|
| A, original | 20250521151220 | 8.640 µm | 24,297 × 8,343 × 8,343 |
| B, alternate reconstruction | 20261223155235 | 8.640 µm | 24,298 × 8,343 × 8,343 |
| C, remount | 20261223111419 | 8.139 µm | 23,878 × 8,732 × 8,732 |

Coordinates are XYZ voxel centers. The native output scale on both axes is 0.05 × 8.139 / 8.640, or 0.04710069444444444. Vertex indices, dimensions and holes are preserved exactly. The rendered pixel grid changes with the pitch. Use the mesh command's --common-raster option separately when pixel alignment to old renders is required. The render sizes in the table use the [VC Reader extent convention](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/tifxyz/tifxyz.cpp). No rendered stacks are included.

All valid vertices were inside the array bounds at A, B and C. This does not test tissue masks or local scan support. Direct A → C output matched the A → B → C composition after float32 rounding. The largest write error was 0.000592 C voxels. The largest A → C → A distance was 0.00000130 A voxels in float64 and 0.000558 A voxels including storage. These are upper bounds rounded outward from this run. Both tifffile and Pillow decoded all 18 target TIFFs identically. Every bounding box was recomputed from valid stored vertices, and all six output UUIDs were distinct.

## Orientation and sampling

The physical Jacobian at each source vertex was computed by central differences with a half-voxel step and multiplied by the target/source pitch ratio. Determinants ranged from 0.99270 to 1.01402. The extreme singular values were 0.99309 and 1.01171, rounded outward. No sampled vertex had a nonpositive determinant. These local checks cannot rule out defects between samples or global self-intersections.

For the triangle check, split each complete quadrilateral along its upper-left to lower-right diagonal. Flag cells whose two consistently ordered triangle normals have a nonpositive dot product. The 34 flagged indices were identical before and after transfer. They are recorded as zero-based [row, column] of the upper-left grid vertex in native_geometry.json. Treat these cells as candidates for inspection. A flag alone cannot diagnose a sheet jump.

An independent check used the pinned upstream [VC Reader CPU grid implementation](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/grid.cpp) through a local adapter. It called vcr::grid::Surface::pointsAt with bicubic interpolation and patchNormalFallback enabled after Python decoded the TIFFs. The 405,699 cell centers queried in each frame gave the same 286,150 supported samples. The returned normals agreed in orientation with the cross product of the column and row tangents. Source normals were transported by the inverse transpose of the local Jacobian. None reversed relative to the target normals. Angular differences had a median of 0.00274°, a 99th percentile of 0.00965° and a maximum of 0.10169°. Interpolating before transfer versus after transfer differed by at most 0.01128 C voxels. This native check covers the geometry kernel only. The full Python vc_reader extension, VC3D GUI and renderer executable were not run.

## Reproduction

Run from a checkout with scrollphase importable and NumPy, SciPy, tifffile and imagecodecs installed. Use new output directories. The following commands list the 24 inputs and run the portable check on an existing mirror containing PHerc1447/segments.

~~~sh
python reproduce_meshes.py --urls
python reproduce_meshes.py --sources local_mirror --out rerun
~~~

To retrieve these files into a **new** mirror, add --fetch. Each bundle is checked against a fixed SHA-256 before transfer. To repeat the Python file checks through the official extension as well, install [vc_reader](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader) and add --vc-reader. The portable check uses analytical bilinear cell normals and the mean of the four vertex Jacobians. Its maximum angular error was 0.10840°. The independent native bicubic results above use a fresh Jacobian at the interpolated position. The native adapter and binaries are not required for the portable check.

The manifest includes every exact source directory URL, the ordered file list, source bundle digests, model checksum, software versions and per-mesh results. SHA256SUMS records all 24 delivered output files relative to the directory containing meshes/. File hashes cover the particular release bytes. TIFF encoding, metadata line endings and floating-point arithmetic can vary across platforms.

## Data credit

Giorgio Angelotti et al., Vesuvius Challenge, *CT Scans of Herculaneum Papyri* (2026). [Dataset citation and credits](https://scrollprize.org/data#how-to-cite) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The derived grids are for noncommercial use under the data terms. Changes are the coordinate transfer, native raster-scale adjustment, regenerated bounds, identifiers and provenance. No ink or text was read for this check.
