# Direct registration on PHerc1447 by height

Remount was closer to the automated CT matches at 276 of 319 accepted evaluation sites and 149 of 175 accepted reserve sites. It also gave higher raw CT correlation at 272 of 334 and 160 of 190 usable grids. These are descriptive, same-site comparisons against a direct scroll-relink refit. The original Remount study was already known when this comparator was added. The two sets sample one specimen.

## Paired results

Positive changes favor Remount. For the FFT matches, the change is the direct refit's distance to the match minus Remount's distance, in 99 keV voxels. For the grids, the change is Remount's Pearson correlation minus the direct refit's correlation. Each paired median is calculated from individual site differences. Subtracting the two method medians gives a different quantity.

| Endpoint | Split | Usable / attempted | Direct median | Remount median | Paired median [95%] | Better / worse |
|---|---|---:|---:|---:|---:|---:|
| FFT distance | Evaluation | 319 / 336 | 0.42718 | 0.20261 | +0.18848 [+0.17093, +0.22371] | 276 / 43 |
| FFT distance | Reserve | 175 / 192 | 0.40083 | 0.21208 | +0.21314 [+0.13463, +0.26212] | 149 / 26 |
| Raw correlation | Evaluation | 334 / 336 | 0.88058 | 0.89386 | +0.00643 [+0.00496, +0.00935] | 272 / 62 |
| Raw correlation | Reserve | 190 / 192 | 0.87573 | 0.89342 | +0.00597 [+0.00410, +0.00865] | 160 / 30 |

There were no ties. Evaluation and reserve 90th-percentile distances fell from 1.15188 to 0.64667 and 0.95117 to 0.48283. Counts strictly above one voxel fell from 38 to 9 and 17 to 1, with no new crossings above one. Counts above two fell from 3 and 2 to zero in both sets. Worst individual regressions were 0.62481 and 0.29176 voxels, and correlation decreases of 0.06420 and 0.02715. The [aggregate report](height_summary.json) retains the tails, failures, other methods and all band counts.

**Coverage.** All 528 attempted sites remain in the denominators. Evaluation had 16 boundary peaks and one ambiguous peak. Reserve had 14 boundary peaks, two ambiguous peaks and one weak peak. An unaccepted correspondence supplies no distance. The grid test separately includes 15 of those 17 sites in each split. Remount improved raw correlation at 11 and 10 of those 15 sites.

The common-grid intersection across methods lost two coordinates on one evaluation grid and 226 across three reserve grids after adding the direct refit. Each split had two grids with fewer than 100 common coordinates. The resulting scored totals were 227,764 and 128,312. Another 81 evaluation coordinates belonged to an unusable grid. Coordinates within a grid never count as separate trials.

## Spatial sensitivity and exposure

There are 24 height bands with 14 planned evaluation and eight planned reserve sites per band. Resample 24 complete bands with replacement 10,000 times, keeping both methods and all usable sites of a selected band together. Use NumPy default_rng with seed 1447 separately for each split. Report the 2.5th and 97.5th percentiles of the resulting site medians. All 24 band medians favored Remount in each row above.

Two additional spatial checks use the same rows. First, combine consecutive bands into 12 fixed pairs starting with bands 0 and 1 and resample those pairs. Second, omit each original band once. Both checks are retrospective.

| Endpoint | Split | 12-pair interval | Range omitting one band |
|---|---|---:|---:|
| FFT distance | Evaluation | [+0.17329, +0.21427] | [+0.18458, +0.19910] |
| FFT distance | Reserve | [+0.13042, +0.27291] | [+0.17892, +0.22274] |
| Raw correlation | Evaluation | [+0.00496, +0.00913] | [+0.00562, +0.00690] |
| Raw correlation | Reserve | [+0.00372, +0.00922] | [+0.00578, +0.00626] |

A nominal exposure check removes sites where either native 64³ test block intersects a traced read box in the same volume. For the wider post hoc check, multiply both half-open box endpoints by each recorded pyramid scale, using levels 1, 2 and 8 together.

| Reads excluded | Split | Attempts removed | FFT usable and paired median | Grid usable and paired median |
|---|---|---:|---:|---:|
| Native only | Evaluation | 5 | 314, +0.19485 | 329, +0.00657 |
| Native only | Reserve | 1 | 174, +0.21354 | 189, +0.00603 |
| Levels 1, 2, 8 | Evaluation | 82 | 240, +0.19910 | 252, +0.00701 |
| Levels 1, 2, 8 | Reserve | 40 | 139, +0.21314 | 150, +0.00587 |

After the wider exclusion, 23 of 24 reserve bands favored Remount on each endpoint. Level 32 preview boxes cover every attempt. The trace ends at the registration return, before the separate 80-window diagnostic. Their nominal boxes establish neither exact training exposure nor independence. The shared specimen, transforms, preview, site selection and correlations across neighboring bands limit inference. Intervals are marginal, with no correction for testing multiple methods, endpoints or subsets.

**What the comparison supports.** The direct refit used 216 final landmarks and Remount used 4,429. A local thin-plate spline using the Remount calibration gave similar distances. Against that spline the paired median advantage was +0.00138 [−0.00073, +0.00327] and +0.00296 [−0.00106, +0.00570]. This supports the practical value of the supplied calibration. It does not isolate algorithm quality or establish true tissue correspondence, ink detection or readability.

## Reproduce

Use the matched and grid CSVs from the private replay. With NumPy installed, run the following from the repository root with a fresh output name.

~~~text
python -B refit/height_stats.py --replay ../local/replay --sites sites.json --footprints ../local/direct/footprints.json --output ../local/heights.json
python -B refit/test_height_stats.py
~~~

The [analysis](height_stats.py) checks the frozen site manifest digest, rejects duplicate or missing attempts and verifies that accepted FFT and grid match statuses agree. The optional footprints argument is needed for the wider overlap and preview checks. Without it, all grid rows must carry the native overlap flag. The [offline tests](test_height_stats.py) cover unequal band sizes, tied effects, failed sites, signed differences and overlap boundaries. Explicitly concatenating each resampled band reproduced all eight principal interval pairs exactly. The replay and original private audit agreed within 1.52 × 10⁻¹⁰ over reported numeric fields.

Sources include [Remount revision b536af14](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5), [scroll-relink revision 8f84ca91](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) and the [Vesuvius Challenge CT data](https://scrollprize.org/data#how-to-cite). See the project data notices for attribution and license terms. Input matches, read boxes, transforms and CT stay private. An AI coding agent prepared this analysis without independent human review.
