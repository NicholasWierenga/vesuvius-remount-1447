# PHerc. 841 · local agreement across two acquisitions

**Local point agreement improved, while the surface test failed.** At the 93 eligible locations among 97 tested, the mean texture score across three grids was 0.64868 for the fit, 0.66084 for official R2 and 0.65658 for the atlas. The fit lost 61 of 93 comparisons to R2. See the [separate surface evidence](../surfaces/evidence/summary.csv). The point results below do not establish a benefit for mesh transfer.

The frozen fit met the directional criterion against official R2 **on both splits**.
The frozen fit met the directional criterion against the public atlas **on both splits**.

The criterion requires a lower median, lower 90th percentile and a positive median within-site reduction on the same accepted matches. The primary comparator was the full official nonlinear map. This is a new fit on PHerc. 841. The earlier PHerc. 1447 study supplied the local reference procedure. No PHerc. 1447 coefficients were used.

## Point discrepancies

D is the 9.366 µm survey. F0 is the 2.403 µm zoom coordinate frame. The local reference used the survey and the zoom at level 2 (9.612 µm). Distance is the Euclidean separation from its automated match in F0 voxels. The reported gain is the median of baseline distance minus fit distance within each site. Wins and losses refer to the fit. Brackets span the central 95% of 10,000 bootstrap draws of 12 whole height bands. These intervals describe variation within one specimen. The maximum column includes the zero-based site index.

### Evaluation

The reference accepted **95 of 144**. It rejected 38 for an empty block, 3 for a boundary peak, 2 for a weak peak, 2 for an ambiguous peak, 2 for insufficient texture and 2 for local disagreement.

| Map | Median | P90 | Maximum (site) | >1 / >2 / >4 | Paired gain [interval] | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen fit | 1.577 | 4.389 | 10.155 (31) | 66 / 38 / 15 | — | — |
| Official R2 | 2.017 | 6.343 | 11.259 (31) | 79 / 49 / 23 | 0.544 [0.433, 0.706] | 69 / 0 / 26 |
| Atlas | 1.742 | 6.115 | 8.402 (42) | 78 / 43 / 18 | 0.217 [0.052, 0.368] | 62 / 0 / 33 |
| R2 / atlas mean | 1.873 | 5.729 | 9.625 (31) | 72 / 46 / 20 | 0.378 [0.256, 0.415] | 66 / 0 / 29 |
| R2 affine | 4.987 | 8.992 | 12.991 (117) | 93 / 84 / 60 | 2.590 [1.841, 3.690] | 89 / 0 / 6 |
| Yuichi affine | 5.364 | 11.097 | 21.388 (117) | 95 / 89 / 67 | 3.799 [2.755, 4.965] | 86 / 0 / 9 |
| Hagh affine | 4.421 | 11.089 | 14.423 (108) | 94 / 87 / 53 | 2.169 [1.792, 3.590] | 86 / 0 / 9 |

The fit's median and P90 correspond to 3.790 and 10.546 µm.

### Reserve

The reference accepted **67 of 96**. It rejected 23 for an empty block, 2 for insufficient texture, 1 for local disagreement, 1 for a weak peak, 1 for an ambiguous peak and 1 for a boundary peak.

| Map | Median | P90 | Maximum (site) | >1 / >2 / >4 | Paired gain [interval] | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen fit | 1.766 | 3.751 | 6.937 (15) | 47 / 28 / 6 | — | — |
| Official R2 | 2.049 | 4.284 | 8.476 (15) | 58 / 36 / 10 | 0.429 [0.161, 0.584] | 46 / 0 / 21 |
| Atlas | 2.109 | 4.055 | 11.225 (15) | 58 / 35 / 7 | 0.232 [0.086, 0.441] | 44 / 0 / 23 |
| R2 / atlas mean | 2.009 | 3.926 | 9.769 (15) | 57 / 34 / 6 | 0.116 [−0.027, 0.541] | 39 / 0 / 28 |
| R2 affine | 3.735 | 8.043 | 11.756 (29) | 66 / 62 / 32 | 2.452 [1.988, 2.947] | 63 / 0 / 4 |
| Yuichi affine | 4.851 | 11.263 | 18.898 (15) | 67 / 61 / 43 | 3.258 [2.884, 3.973] | 62 / 0 / 5 |
| Hagh affine | 3.976 | 11.869 | 18.105 (29) | 66 / 57 / 32 | 1.957 [1.508, 3.355] | 61 / 0 / 6 |

The fit's median and P90 correspond to 4.243 and 9.013 µm.

### Where the fit missed

The atlas had a smaller maximum on evaluation. The two largest fit discrepancies in each split are shown below. Reserve site 35 passed both local checks and still favored both published maps. Neither check guarantees the fit will land on the right layer.

| Split | Site | Height band | R2 | Atlas | Fit | Local confirmation | Complete grid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evaluation | 31 | 10 | 11.259 | 8.176 | 10.155 | No | No |
| Evaluation | 12 | 4 | 6.922 | 7.279 | 9.238 | No | No |
| Reserve | 15 | 6 | 8.476 | 11.225 | 6.937 | No | No |
| Reserve | 35 | 10 | 2.347 | 3.639 | 6.473 | Yes | Yes |

The point-only R2 / atlas mean averages the predicted coordinates before measuring distance. Its paired interval on reserve spans zero. The smaller median and P90 for the fit do not establish a clear paired advantage over that inexpensive average throughout the specimen.

## Fixed-grid agreement

These are medians of raw Pearson correlations on common grid positions. Eligibility is independent of FFT acceptance. Counts of shared and positive source samples include every attempt before the contrast and size checks. Positive paired change favors the frozen fit. See [all controls and subsets](evidence/results.csv).

| Split | Eligible / attempts | Shared / source samples | Official R2 | Atlas | Fit | Gain vs R2 [interval] | Gain vs atlas [interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evaluation | 102 / 144 | 76,453 / 76,453 | 0.8647 | 0.8692 | 0.8750 | 0.0030 [0.0010, 0.0052] | 0.0021 [0.0005, 0.0055] |
| Reserve | 68 / 96 | 53,278 / 53,278 | 0.8794 | 0.8788 | 0.8926 | 0.0038 [0.0023, 0.0060] | 0.0026 [0.0016, 0.0055] |

The grid had too few samples on 39 evaluation and 22 reserve attempts. Low contrast removed another 3 and 6. The primary grid allows zeros in the zoom and drops zero source samples. A shared mask edge can inflate raw correlation.

## Sensitivity to masks and earlier calibration

**No accepted pair passed the whole-block check.** Both full 64³ arrays had to be positive everywhere and have sufficient contrast. The data cannot resolve how the FFT reference would behave with this strict support requirement. A zero may mark a mask or an isolated low-intensity sample. Each row uses the same points across all listed methods. Local confirmation requires positive interpolation taps with adequate contrast, a raw correlation of at least 0.60 and no larger correlation after six one-voxel perturbations. The complete grid checks every positive-weight corner for all maps on all 729 grid positions. Small subsets are highly unstable.

| Split and subset | Sites | R2 median | Atlas median | Fit median | Fit P90 | Gain vs R2 [interval] | Gain vs atlas [interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evaluation · eligible on both endpoints | 95 | 2.017 | 1.742 | 1.577 | 4.389 | 0.544 [0.433, 0.706] | 0.217 [0.052, 0.368] |
| Evaluation · whole blocks positive | 0 | — | — | — | — | — | — |
| Evaluation · whole blocks and grid | 0 | — | — | — | — | — | — |
| Evaluation · locally confirmed | 53 | 1.371 | 1.151 | 1.077 | 2.728 | 0.433 [0.177, 0.650] | 0.145 [0.051, 0.358] |
| Evaluation · confirmed and complete grid | 50 | 1.367 | 1.113 | 1.077 | 2.494 | 0.424 [0.091, 0.623] | 0.165 [0.051, 0.358] |
| Evaluation · clear of atlas controls | 67 | 2.158 | 2.023 | 1.657 | 4.801 | 0.514 [0.252, 0.634] | 0.217 [−0.067, 0.362] |
| Reserve · eligible on both endpoints | 66 | 2.049 | 2.087 | 1.709 | 3.597 | 0.404 [0.161, 0.578] | 0.246 [0.096, 0.442] |
| Reserve · whole blocks positive | 0 | — | — | — | — | — | — |
| Reserve · whole blocks and grid | 0 | — | — | — | — | — | — |
| Reserve · locally confirmed | 41 | 1.859 | 1.721 | 1.630 | 3.276 | 0.323 [−0.026, 0.503] | 0.232 [0.074, 0.441] |
| Reserve · confirmed and complete grid | 40 | 1.804 | 1.706 | 1.507 | 3.300 | 0.308 [−0.026, 0.503] | 0.208 [0.041, 0.418] |
| Reserve · clear of atlas controls | 47 | 2.347 | 2.165 | 1.940 | 4.007 | 0.572 [0.284, 0.757] | 0.343 [0.041, 0.824] |

The reserve interval against R2 spans zero after local confirmation, both with and without the complete-grid requirement. The evaluation interval against the atlas spans zero when sites close to its controls are excluded. The atlas exclusion requires both block centers to be more than 160 working-grid voxels from its published landmarks and review sites in maximum coordinate distance. This cannot rule out all prior use of nearby material.

### Grid sensitivities

A complete grid requires positive support at every contributing interpolation corner for every map, on all 729 samples, with standard deviation at least 3 for all signals. It can pass when an unrelated block voxel is zero. The point-only mean is excluded from grid tests by design.

| Split and subset | Sites | R2 median r | Atlas median r | Fit median r | Gain vs R2 [interval] | Gain vs atlas [interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Evaluation · eligible on both endpoints | 95 | 0.87129 | 0.87448 | 0.88124 | 0.00332 [0.00175, 0.00552] | 0.00230 [0.00052, 0.00571] |
| Evaluation · complete grid | 61 | 0.89184 | 0.89175 | 0.90083 | 0.00261 [0.00181, 0.00490] | 0.00210 [−0.00079, 0.00571] |
| Evaluation · confirmed and complete grid | 50 | 0.90319 | 0.90758 | 0.90576 | 0.00259 [0.00126, 0.00441] | 0.00202 [0.00040, 0.00568] |
| Evaluation · clear of atlas controls | 74 | 0.86179 | 0.86915 | 0.87068 | 0.00214 [0.00046, 0.00332] | 0.00056 [−0.00153, 0.00475] |
| Reserve · eligible on both endpoints | 66 | 0.88114 | 0.88387 | 0.89351 | 0.00375 [0.00178, 0.00615] | 0.00263 [0.00163, 0.00550] |
| Reserve · complete grid | 42 | 0.88980 | 0.89319 | 0.90061 | 0.00274 [0.00003, 0.00441] | 0.00244 [0.00023, 0.00526] |
| Reserve · confirmed and complete grid | 40 | 0.89388 | 0.89336 | 0.90131 | 0.00274 [0.00003, 0.00440] | 0.00244 [0.00058, 0.00526] |
| Reserve · clear of atlas controls | 48 | 0.87390 | 0.86675 | 0.88790 | 0.00375 [0.00237, 0.00775] | 0.00408 [0.00100, 0.00888] |

Among the 50 locally confirmed evaluation matches with complete grids, the atlas has a higher median r. The fit wins 32 of the 50 paired comparisons. A median of within-site gains can differ in sign from a difference of medians. These checks reuse the original blocks and do not remove mask effects from the original FFT search.

## Public diagnostic

Of the 43 previously published units marked lines-up, 36 lie within 160 working-grid voxels of a training block center in at least one frame. Public locations and outcomes were known before this study. Use these numbers only to check compatibility with published scoring.

| Map | Median | P90 | Maximum | Worst ID | Above 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen fit | 0.991 | 2.501 | 3.475 | p0032 | 0 |
| Official R2 | 1.267 | 2.910 | 8.012 | p0086 | 2 |
| Atlas | 1.422 | 2.338 | 3.889 | p0086 | 0 |
| R2 / atlas mean | 1.390 | 2.550 | 5.841 | p0086 | 2 |
| R2 affine | 3.549 | 7.804 | 9.476 | p0086 | 20 |
| Yuichi affine | 4.631 | 7.907 | 21.593 | p0078 | 29 |
| Hagh affine | 3.219 | 8.329 | 14.708 | p0022 | 18 |

The atlas retains the lowest public P90. Height-band variation, interpolation noise, boundaries, the coarser zoom working grid and neighboring layers all limit interpretation. These are automatic local correspondences on one specimen. They cannot verify a particular sheet, ink or text.

Derived from the CT data of Giorgio Angelotti et al., Vesuvius Challenge (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [credits and changes](SOURCES.md), [the plan](PLAN.md) and [access checks](GOVERNANCE.md).
