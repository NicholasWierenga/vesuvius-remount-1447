# PHerc1447 independent local reference vectors

**Frozen 25 December 2026, 23:51:13 UTC.** The measurement implementation and rejection gates below were unchanged between the first five-site pilot and the full development run. This protocol records those decisions after development diagnostics, before access by this reviewer to any evaluation or reserve level-0 data or candidate-map results. The SHA-256 of independent_fft.py is `02d554949c920baf11a82822c46dde58ea6a1a753ca8aefc0fd951e469c87a55`. The site list digest is `ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b`. Source and result hashes and tested versions are in dev-summary.json. No held-out reference measurements were generated here.

## What is measured

Each manifest row identifies three original 64³ level-0 blocks. The two tasks are 20250521151220 (old) → 20261223111419 (dec) and 20261223155235 (sharp) → 20261223111419 (dec). Coordinates are XYZ in their respective scan's level-0 voxel-center convention. Each block starts at 64 times the corresponding row tuple. Arrays have ZYX order. A December voxel is 8.139 µm. No model training is involved.

The prior is limited to the linear 3×3 part of the [published old-to-December affine](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/results/20250521151220-to-20261223111419.json), multiplied on the right by the linear part of [the sharp-to-old affine](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/transforms/PHerc1447-20261223155235-to-20250521151220/transform.json) for sharp inputs. Call this matrix L. No translations, deformation parameters, control points, matched estimates, candidate coefficients or candidate residuals enter the calculation. The provided block pairing already places the observation in a shared neighborhood. This tests local correspondence inside that neighborhood, not global search or complete registration.

1. Center the two blocks at 31.5 and resample the source onto target pitch/orientation through inverse L with cubic interpolation. Keep December intensities at their native samples. Use a difference of Gaussians with widths 0.75 and 2.15, clip at ±48, and drop two voxels from every face.
2. Compute linear, zero-padded 3D FFT cross-correlation on the remaining 60³ arrays. At every lag subtract the product of the local sums divided by overlap size, then normalize by the two overlap-specific centered energies. There is no periodic wrap. Search integer shifts ±41 in X and Y, ±52 in Z. Disallow fewer than 8,000 shared samples and either local variance below 4. Positive d means compare oriented source at q to December at q+d. The runner selects the maximum normalized correlation and the best competitor at least four voxels away.
3. Refine the 3D shift with five damped symmetric steps and a sixth diagnostic step. The two sampled positions move by opposite half-steps on a fixed interior grid. The Jacobian uses averaged finite-difference gradients, residuals are contrast-normalized, and a bounded influence weight limits large residuals. The unknown is one translation only. Record gradient conditioning, remaining step, normalized correlation and 75th percentile of local residual corrections in the overlap octants.
4. With displacement d now in XYZ December voxels, source center S and target center T in global coordinates, report `source_xyz = S − 0.5 L⁻¹d` and `target_xyz = T + 0.5 d`. This avoids predicting a correspondence outside the measured overlap. For a candidate forward map M, use the Euclidean length of `M(source_xyz) − target_xyz` in December voxels. For an inverse-only map, explicitly convert the direction or report the different error frame. Keep the two source types separate, as accepted sites and overlap midpoints differ.

## Failure handling and paired analysis

The JSONL contains one row per attempted site and source. A rejected row may contain a diagnostic vector. Only `status == "ok"` is a usable reference. Retain non-OK rows in denominator and failure tables. No substitution, threshold adjustment, agreement screening by the candidate's predictions or deletion of high-error outliers is allowed in the frozen analysis.

| First applicable flag | Trigger |
|---|---|
| missing_block / error / empty_block / insufficient_texture | Local file missing or sparse, decode or processing failure, blank array, or no permitted lag |
| boundary_peak | Integer maximum at any search boundary or fewer than 9,000 shared samples |
| weak_peak | Integer NCC below 0.30 or refined NCC below 0.38 |
| ambiguous | Difference from the distant competitor below 0.055 |
| aperture | Smallest/largest gradient-information eigenvalue ratio below 0.006 |
| unstable | Absolute subpixel update beyond 1.20 in any coordinate, or remaining step norm over 0.12 |
| local_disagreement | 75th percentile octant correction above 0.75 voxel |

The flags array keeps co-occurring quality issues. Report median, 90th and 95th percentile, maximum, counts above 1, 2 and 4 December voxels, and paired wins/losses on a common accepted set. Count missing predictions separately for every map. Preserve band/site keys for clustered intervals and paired comparisons. Do not equate the two reconstructions of a source with independent physical replicates. A strong peak can still identify a neighboring winding. Agreement of multiple automated criteria cannot authenticate sheet identity or reveal text.

## Reproduction

Use Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and vc-delta3d 0.3.2, the tested versions. Setting OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 in the invoking environment avoids nested parallelism. The code has no automatic network fallback. It expects cache/ck.json, cache/relsharp.json and the existing cache/{old,sharp,dec}/0/blocks/Z_Y_X.bin VC-Delta3D payloads. It opens only the split explicitly requested, defaults to development and creates a new file without overwriting previous results. An absent block is a reported failure.

```text
python independent_fft.py --split dev --source both --sites ../sites.json --cache ../data --workers 2 --out replay.jsonl
```

For in-memory inputs use `measure(source, target, source_origin_xyz, target_origin_xyz, linear)`. For manifest rows iterate `run_site((global_index, row), cache, linear_parts(cache))`. The global index is zero-based in the full sites.json array. Each December-target comparison has its own source and target array hash. The command-line options accept another split when the study owner opens it. The control script checks.py is development-only, writes checks.json in a fresh directory, and requires a copy of the source files with the same parent data layout.

## Development diagnostics

The development split has 192 triplets. Runtime for both sources was 93 seconds locally with two workers. No train, eval or reserve native blocks were loaded for these tests. The first five development rows were repeated in the full run.

| Diagnostic | Old → Dec | Sharp → Dec |
|---|---:|---:|
| Accepted / attempted | 192 / 192 | 181 / 192 |
| First failure boundary / weak | 0 / 0 | 10 / 1 |
| Median accepted integer NCC | 0.88767 | 0.88754 |
| Median accepted refined NCC | 0.91532 | 0.91569 |
| Median accepted peak gap | 0.29883 | 0.33502 |
| Median accepted shared samples | 84,339 | 68,904 |
| Median accepted octant residual, voxels | 0.19826 | 0.15799 |

On every eighth development site, alternating source, checks.py imposed a known subvoxel shift with seed 701044, independent linear interpolation, nonlinear contrast and added noise. Across 24 accepted controls the median displacement error was 0.03385 December voxel, 95th percentile 0.04884 and maximum 0.05555. For a negative control each source was instead paired with a different development target 91 rows away modulo the split length. None of 24 was accepted. Five FFT Pearson coefficients matched direct zero-wrap overlap calculations within 2.24 × 10⁻⁹. These controls test lag sign, axes and numerical behavior under controlled perturbations. They do not provide ground-truth cross-acquisition error on the real scans.
