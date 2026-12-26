# PHerc. 841 registration on the development set

The selected **isotropic Matérn correction** reduced the median discrepancy from 1.720 to 1.390 fine-scan voxels against full R2. Its 90th percentile fell from 5.140 to 3.919 voxels, while its worst discrepancy rose from 12.625 to 15.164. Simpler radial basis function (RBF) fits achieved lower values on individual measures. These comparisons informed model selection and cannot establish performance on withheld data.

## Data and measurement

The [Vesuvius Challenge PHerc. 841 scans](https://scrollprize.org/data_browser/PHerc0841) are two ESRF acquisitions. D0 denotes the survey volume `20250821151531` at 9.366 µm per voxel. F0 denotes the fine volume `20260319124803` at 2.403 µm. Matching used 64³ blocks from D0 and the fine scan’s level 2 (9.612 µm). A spatial split assigned training and development blocks to separate groups before matching.

The fits used **1,513 training matches**. The two development batches yielded 51 of 72 and 84 of 120 accepted matches. The 57 exclusions comprised 43 sparse survey blocks, six sparse fine blocks, five support failures, two flat signals and one scale failure. All comparisons below use the same 135 accepted automated correspondences. The development pilot is excluded.

For a survey location `x` and estimated survey-frame shift `s`, the fine reference is `R2(x + s)`. Forward error is the Euclidean distance from the predicted fine position to that reference. Reverse error maps the same reference back to `x`. Coordinates are absolute level-zero XYZ voxel centers. The two directions reuse each correspondence.

## Comparison with fixed maps and alternative fits

The [full official R2 map](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json) and [ericnyt’s atlas](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d) each use their respective nonlinear deformation in each direction. The equal blend averages the two predicted positions. The selected model applies its correction in D0 before full R2 and uses no atlas mixing.

| Method | Forward median | Forward P90 | Forward max | Above 4 | Reverse median | Reverse P90 |
|---|---:|---:|---:|---:|---:|---:|
| Full R2 | 1.720 | 5.140 | 12.625 | 23 | 0.441 | 1.318 |
| Full atlas | 1.786 | 4.756 | 12.028 | 21 | 0.458 | 1.218 |
| Equal blend | 1.603 | 4.577 | 12.235 | 22 | 0.411 | 1.173 |
| Matérn, isotropic (selected) | 1.390 | 3.919 | 15.164 | 13 | 0.357 | 1.004 |
| Matérn, longer Z scale | 1.382 | 4.153 | 14.130 | 15 | 0.354 | 1.065 |
| RBF `rbf1_0.15` | 1.371 | 4.021 | 16.953 | 14 | 0.351 | 1.031 |
| RBF `rbf2_0.15` | 1.447 | 3.641 | 16.894 | 10 | 0.371 | 0.934 |

Forward columns use F0 voxels. “Above 4” counts forward discrepancies greater than 9.612 µm. Reverse columns use D0 voxels.

Both Matérn 3/2 fits were projected onto a lattice with 160 D0 voxel spacing, tapered over 1,280 D0 voxels using the third-nearest training match, and capped at three D0 voxels. The isotropic length scale was 768 D0 voxels. The alternative doubled the Z scale. The variance rule was `0.5 × clip((0.9 / NCC)^p, 0.25, 8)`, with normalized cross-correlation (NCC) and powers 4 and 8 respectively.

## Screening and limitations

The isotropic fit had smaller forward errors at 84 sites against R2, 91 against the atlas and 83 against the equal blend. It lost at 51, 44 and 52 sites respectively, with no ties. Median and P90 improvements persisted after omitting any one of 12 height bands. Each band had only 8–15 matches. The highest band accounted for 35% of the isotropic fit’s total adverse change against the atlas. Both Matérn fits had worse P99 and maximum discrepancies than all three fixed maps.

The same sites were reused for a 36-variant Gaussian process screen. One exploratory variant achieved a forward median of 1.357 and P90 of 3.894. Such comparisons are sensitive to repeated selection. The table reports the frozen fits alongside alternatives, with no claim of a uniquely optimal method. These measurements address local correspondence on accepted matches within one specimen. They do not establish correct sheet identity or readability.

The Vesuvius Challenge provides the [PHerc. 841 data](https://scrollprize.org/data_browser/PHerc0841) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
