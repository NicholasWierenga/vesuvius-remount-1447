# Independent surface panel checks

The replay reproduced **all 527 selected vertices, all 527 profile decisions and all 35 summary rows**. The 513 accepted profiles measure agreement along a local normal at stored vertices. A rasterized surface can have different support. In particular, the illustrated reversal at site 68 has a valid stored vertex and four axial neighbors, but its lower-right diagonal is missing. Keep the reversal in the planned results.

## Sampling and physical scale

The [geometry replay](geometry.json) verifies the six source mesh digests, independently builds orthogonal tangents by Gram–Schmidt, transports normals by inverse transpose, evaluates the two published radial-basis transforms and checks every extremal ray position. The HARMOS bridge uses its pinned upstream point mode. The selection replay imports neither the panel script nor the candidate fit.

- Of 283,612 interior vertices with four valid neighbors, 15,328 were eligible before the spatial draw. The seeded draw reproduced all IDs, row and column positions, and ordering. Maximum coordinate difference was below 4 × 10⁻¹² voxel.
- All 527 source centers occupy distinct odd-parity 256³ cells. Minimum clearance from a cell face was 16.052 voxels. The A and C profile footprints fit their designated 64³ blocks. Minimum remaining margins were approximately 0.04370 A and 0.00875 C voxels.
- All 527 native blocks were distinct within each frame. None intersected the corresponding earlier native block list. A total of 16 A, 74 B and 70 C selected blocks were directly adjacent to an earlier block under the maximum-coordinate distance. The B addresses serve the exclusion check. The profiles use A and C intensities only. This separation does not establish independent tissue samples.
- Selected A heights span about 3,037–14,481 voxels. Coverage is restricted to the six mesh interiors. A and C pitches are 8.640 and 8.139 µm. The 0.5 A depth step is 4.320 µm. The 0.25 C search step is 2.03475 µm. After pitch conversion, the public linear transform's singular values range from 0.99787 to 1.00105. The transported ray and target normal differ by at most 0.182°. This small angle reflects the affine's deviation from a similarity.

## Measurement and exclusions

The [numerical replay](profiles.json) reads paired compressed blocks from the existing local cache. It implements trilinear interpolation by explicit corner sums, Pearson correlation by a correlation matrix and substep refinement by fitting a three-point quadratic. It reuses the frozen candidate coefficients and public HARMOS implementation, so this is a check on numerical execution within the same experiment. Its largest absolute difference from any reported profile field was below 3.2 × 10⁻¹².

| Decision | Count |
|---|---:|
| Accepted | 513 |
| Incomplete support | 3 |
| Low source contrast | 6 |
| Weak peak | 2 |
| Search boundary | 2 |
| Ambiguous | 1 |

At IDs 101, 129 and 487 a raw A interpolation corner had zero intensity and positive weight. The blocks were present and every interpolated value was nonzero. The implementation applies the stricter raw-corner interpretation of complete support. A failed reference leaves the normal discrepancy unknown.

The prior mean's median / P90 absolute discrepancies were 0.281 / 0.748 C voxels. The two-stage route gave 0.201 / 0.518, and HARMOS followed by the direct map gave 0.188 / 0.509. The two-stage route improved on the mean at 337 accepted sites and lost at 176. At site 264 its discrepancy reached 1.634 C voxels. Each reported map correlation linearly interpolates the common Pearson-versus-shift curve on the normal axis. Tangential displacements are omitted. No accepted prediction lay outside the searched range.

## Stored coordinates and render pixels

The [native support audit](renderer_support.json) used the [official vc_reader CPU grid implementation](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/grid.cpp) through the companion CPU test adapter. The adapter substitutes an in-memory volume crop and serial work dispatcher. Python decoded the TIFFs and VC-Delta3D blocks. The full Python extension, native file reader, VC3D application and renderer executable were outside this check.

- Reprojecting the actual float32 target vertices onto the planned normals gave median / P90 0.20074 / 0.51815 C voxels. The largest change in projected shift from the double-precision prediction was 0.000465 voxel or less. No win or half-voxel classification changed.
- Native bicubic queries require a complete four-corner cell. At the exact grid coordinates, 523 / 527 sites had support. IDs 68, 222, 358 and 462 lacked it. At the nearest native output pixel, 521 / 527 had support. IDs 68, 368, 469, 490, 495 and 520 lacked it. Of the 513 accepted profiles, 508 had a supported nearest render pixel.
- Across those 521 available pixels the median 3D distance to the stored vertex was 0.398 voxel. Most of this offset was tangential. Median absolute projection onto the planned normal was 0.00062 voxel and the maximum was 0.00865 voxel or less. These are sampling differences.
- The [six-case probe](probe.json) used the first selected vertex for each segment. Nine integer offsets, −4 through +4 C voxels, were sampled at the exact vertex and the nearest native raster pixel. All 108 intensity values agreed with independent trilinear sampling after integer rounding. The largest floating-point difference was below 0.000017 intensity units. Direct native surface sampling and prepared-point sampling produced identical floating-point and display values at the raster pixels.
- The [two illustrated cases](illustrations.json) are the median change at 411 and the median reversal at 68, with lower ID breaking a tie. At 411 the closest pixel lies 0.442 C voxel from the stored vertex. At 68, geometry and intensity from the unsupported render pixel remain null. A separate prepared-point check reads the stored C vertex with its centered-neighbor normal. It verifies a usable ray at the stored vertex and does not create a substitute render pixel.

## Offline replay

Run from this directory with the registration package importable. The commands assume you already reproduced the six meshes and profiles, and prepared the optional [RayGuard native comparison kit](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137/evidence/native) in a separate checkout. Adjust the paths to its source and build folders. Choose unused output paths. The geometry and profile replays require the original verified comparator cache, including HARMOS. The native probes need no comparison code. They use the Rays kit's trusted local CPU build and a separate path to its Python adapter. The scripts never download data.

```sh
python geometry_audit.py --repo .. --samples ../../source-grids --cache ../data --out ../../checked-geometry.json
python profile_audit.py --repo .. --cache ../data --scores ../surface/scores --out ../../checked-profiles.json
python probe.py --repo .. --cache ../data --kit ../../vesuvius-rayguard/evidence/native --library ../../native-build --out ../../checked-probe.json
python probe.py --repo .. --cache ../data --kit ../../vesuvius-rayguard/evidence/native --library ../../native-build --site 411 --site 68 --out ../../checked-illustrations.json
python renderer_support.py --repo .. --scores ../surface/scores --kit ../../vesuvius-rayguard/evidence/native --library ../../native-build --out ../../checked-renderer_support.json
```

The probe accepts repeatable `--site` arguments. The JSON stores support, coordinates, numerical differences and hashes of rounded vectors. No CT stack or native binary is included. The tested numerical stack used Python 3.12, NumPy 2.5.5, SciPy 1.18.1, tifffile 2026.12.12 and vc-delta3d 0.3.2.

Derived from Giorgio Angelotti et al., Vesuvius Challenge, *CT Scans of Herculaneum Papyri* (2026). [PHerc. 1447 catalogue](https://scrollprize.org/data_browser/PHerc1447) · [Dataset citation](https://scrollprize.org/data#how-to-cite) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The changes are coordinate mapping, surface sampling and calculated summaries.
