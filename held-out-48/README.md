# External check on 48 PHerc. 1447 CT matches

**Remount 1447 landed closer to 46 of the 48 published local matches than ckchmod’s own spline.** Its median discrepancy was 0.321 target voxels (2.61 µm), compared with 0.861 for ckchmod and 0.856 for scroll-relink. All 48 predictions were within one voxel of the automated reference. A hybrid that shares our remount field gave a slightly smaller median and a larger 90th percentile. Neither difference from the hybrid was conclusive.

This checks the complete route from the original 116 keV reconstruction (A, `20250521151220`) to the separate 99 keV acquisition (C, `20261223111419`). Researchers working with an original mesh can use this route to choose a starting point for inspecting the remount. These distances measure agreement with an automated location. They cannot certify physical registration accuracy, sheet identity or legibility.

## All 48 sites

Each method starts from the same published A coordinates. Distances are Euclidean in level-zero C voxels of 8.139 µm. Lower is better. The last column counts sites where Remount 1447 had smaller discrepancy. All references were usable, every map returned finite in-bounds coordinates and no site was dropped.

| Map | Median | 90th percentile | Worst | Over 1 voxel | Remount wins |
|---|---:|---:|---:|---:|---:|
| Remount 1447 | 0.321 | 0.538 | 0.832 | 0 | — |
| ckchmod | 0.861 | 1.566 | 3.054 | 15 | 46/48 |
| scroll-relink | 0.856 | 1.490 | 1.957 | 18 | 43/48 |
| Mean of both public predictions | 0.799 | 1.473 | 1.804 | 14 | 42/48 |
| HARMOS followed by our B → C field | 0.305 | 0.720 | 1.030 | 1 | 22/48 |

The hybrid substitutes HARMOS’s default point transfer from A to VCTomo (B, `20261223155235`) and retains our B → C field. The two public alternatives each include their complete nonlinear corrections. The coordinate mean is formed before computing distances.

| Remount 1447 minus comparator | Difference of medians [95% interval] | Difference of 90th percentiles [95% interval] |
|---|---:|---:|
| ckchmod | −0.540 [−0.732, −0.336] | −1.028 [−1.565, −0.624] |
| scroll-relink | −0.535 [−0.723, −0.323] | −0.953 [−1.205, −0.659] |
| Coordinate mean | −0.478 [−0.616, −0.426] | −0.935 [−1.242, −0.591] |
| Hybrid | +0.016 [−0.043, +0.063] | −0.182 [−0.229, +0.083] |

Negative differences favor Remount 1447. These are descriptive percentile intervals from 20,000 paired resamples of twelve whole depth strata, four sites per stratum. All methods shared each draw. No multiple-comparison adjustment was applied. One hybrid comparison and none of the other comparisons fell within ±0.0005 voxel on an individual site. The [aggregate report](results.json) also gives the median paired site difference, leave-one-stratum ranges and one-, two- and five-voxel counts.

## How much spatial support was shared?

The [48 matches](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/results/test.csv) were reserved by **ckchmod**. Their [protocol](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/PLAN.md) estimates a local CT translation around a preview alignment, independently of their fitted spline. The table contains measured positions from those local searches. It is a retrospective external test for Remount 1447. Our calibration used the published maps to initialize search neighborhoods. Both projects used whole-scroll previews.

Test supports span 128³ native voxels each. Three C boxes (site IDs 35, 39 and 48) intersect planned calibration blocks. No A box does. The [fixed screening rules](PROTOCOL.md) retain the full set as primary and report three nested subsets. Each cell below gives **median / 90th percentile** in C voxels.

| Spatial screen | Sites | Depth strata | Remount 1447 | ckchmod | scroll-relink | Coordinate mean | Hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disjoint A and C calibration boxes | 45 | 12 | 0.331 / 0.543 | 0.919 / 1.576 | 0.899 / 1.470 | 0.799 / 1.483 | 0.313 / 0.737 |
| 64-voxel calibration buffer in A, B and C | 23 | 11 | 0.331 / 0.656 | 0.972 / 1.594 | 0.899 / 1.475 | 0.892 / 1.582 | 0.313 / 0.832 |
| Strict screen including other planned sites and prior landmarks | 15 | 9 | 0.291 / 0.744 | 0.987 / 1.971 | 0.998 / 1.470 | 1.074 / 1.704 | 0.306 / 0.830 |

The strict subset also excludes proximity to the original development, evaluation and reserve manifests and both public splines’ fit landmarks. The B screen uses affine-transformed bounding boxes as a proxy. No subset guarantees physical independence. The separate surface-profile experiment was outside calibration and outside these screens. Do not pool the experiments as independent samples.

## Reproduce without CT or a GPU

From the Remount 1447 checkout root, use the Python 3.12 environment in the [reproduction guide](../REPRODUCE.md). The first command tests synthetic cases and internal consistency offline. Only the second command needs a network connection. Choose a private cache outside the checkout. The scoring step imports the pinned [HARMOS implementation](https://github.com/AndreasHad04/vctomo-align/blob/a257f104a8124a20679e09ee5203cf07704103d5/align.py) after checksum verification.

~~~sh
python held-out-48/test_held_out.py -v
python held-out-48/evaluate48.py inputs --cache ../reference-48
python held-out-48/evaluate48.py reproduce --cache ../reference-48
python held-out-48/evaluate48.py score --cache ../reference-48 --verify --out ../replay-48.json
~~~

If this directory is elsewhere, give the script an explicit `--repo` path to the trusted checkout. `--out` requires a new file. [evaluate48.py](evaluate48.py) checks the external plan and input hashes, then reproduces the published affine and spline discrepancies before scoring the other routes. [overlap.py](overlap.py) checks every planned calibration block and validates the training records against their manifests. No parameters are fitted.

The reproduced affine median, 90th percentile and maximum were 6.867, 10.982 and 17.042. The corresponding spline results were 0.861, 1.566 and 3.054. All 96 individual discrepancies were within 0.000097 voxel of [the published values](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/results/metrics.json), consistent with the CSV’s four-decimal coordinates.

## Sources and reuse

The [upstream evaluation](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/evaluation.py) defines XYZ column order and the direction of the measured shift. The [site design](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/design.py) determines the depth strata. Credit ckchmod for the correspondences and forward transform, [milosontheGIT](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) for scroll-relink and [Andreas Hadjinicolaou](https://github.com/AndreasHad04/vctomo-align/tree/a257f104a8124a20679e09ee5203cf07704103d5) for HARMOS.

The underlying [Vesuvius Challenge CT scans](https://scrollprize.org/data#how-to-cite) are credited to Giorgio Angelotti and collaborators, ESRF Grenoble and the Biblioteca Nazionale di Napoli, Officina dei Papiri Ercolanesi. The [project’s full data credits](../DATA.md) and [ckchmod’s data notice](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/DATA.md) apply. These derived statistics add new map comparisons, spatial screens and uncertainty estimates. They are shared for noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [project MIT license](../LICENSE) covers our original code and documentation. Inputs are fetched separately under their source terms. No endorsement or human technical review is implied. AI coding agents implemented and checked the analysis.
