# PHerc.841 registration on held-out CT regions

The [frozen registration](assessment/README.md) placed survey points closer to automated local CT matches than the [full official R2 transform](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json) on both splits. Median paired reductions were **1.31 µm on evaluation** and **1.03 µm on reserve**. The fit also met the same directional criterion against [ericnyt’s public atlas](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d). That criterion required a lower median, a lower 90th percentile and a positive median improvement at matched sites.

The automated reference accepted **95/144 evaluation pairs** and **67/96 reserve pairs**. Empty blocks accounted for 38 and 23 exclusions respectively. The other 11 and 6 failed texture, peak or local agreement checks. Every map was compared on the same accepted pairs within each split.

## Distance from the local reference

Distances are in fine-grid level-zero voxels (F0), followed by approximate micrometers in parentheses. One F0 voxel is 2.403 µm. The last column counts sites where the frozen fit was closer or farther than that row’s comparator. There were no ties.

| Split | Map | Median | P90 | Maximum | Closer / farther |
|---|---|---:|---:|---:|---:|
| Evaluation | Frozen fit | 1.577 (3.79) | 4.389 (10.55) | 10.155 (24.40) | — |
| | Official R2 | 2.017 (4.85) | 6.343 (15.24) | 11.259 (27.06) | 69 / 26 |
| | Atlas | 1.742 (4.19) | 6.115 (14.69) | 8.402 (20.19) | 62 / 33 |
| | Equal-weight R2 and atlas | 1.873 (4.50) | 5.729 (13.77) | 9.625 (23.13) | 66 / 29 |
| Reserve | Frozen fit | 1.766 (4.24) | 3.751 (9.01) | 6.937 (16.67) | — |
| | Official R2 | 2.049 (4.92) | 4.284 (10.29) | 8.476 (20.37) | 46 / 21 |
| | Atlas | 2.109 (5.07) | 4.055 (9.74) | 11.225 (26.97) | 44 / 23 |
| | Equal-weight R2 and atlas | 2.009 (4.83) | 3.926 (9.43) | 9.769 (23.47) | 39 / 28 |

Paired gain measures each comparator’s distance minus the fit’s distance at the same site, then takes the median. Brackets show descriptive 95% intervals from 10,000 bootstrap draws over 12 whole height bands.

| Comparator | Evaluation gain, F0 | Reserve gain, F0 |
|---|---:|---:|
| Official R2 | 0.544 [0.433, 0.706] | 0.429 [0.161, 0.584] |
| Atlas | 0.217 [0.052, 0.368] | 0.232 [0.086, 0.441] |
| Equal-weight R2 and atlas | 0.378 [0.256, 0.415] | 0.116 [−0.027, 0.541] |

**The worst evaluation discrepancy exceeded both the atlas and the equal-weight mean.** The fit missed the local reference by more than 4 F0 voxels (9.61 µm) at 15/95 evaluation and 6/67 reserve sites. The equal-weight mean also had six such reserve misses, and the reserve interval for the paired advantage over that mean includes zero.

## Cross-checks and limits

A separate fixed-grid intensity check admitted 102/144 evaluation and 68/96 reserve pairs independently of local-match acceptance. Median raw Pearson correlations for fit, R2 and atlas were 0.8750, 0.8647 and 0.8692 on evaluation, then 0.8926, 0.8794 and 0.8788 on reserve. Median paired gains versus R2 were modest at 0.0030 and 0.0038.

No matched pair had two entirely positive blocks. Among 41 locally confirmed reserve sites the gain interval versus R2 included zero. The same was true versus the atlas on 67 evaluation sites away from atlas controls. On the separate public diagnostic, the atlas had a lower P90 than the fit (2.338 versus 2.501 F0). Public outcomes were known in advance, and 36 of 43 positive public units were near training blocks.

The survey pitch was 9.366 µm. The reference used the fine scan at level 2, with 9.612 µm spacing. Reporting distance in F0 units does not establish native-resolution accuracy. Local matching can select a neighboring winding. This study used a fresh PHerc.841 fit after work on PHerc.1447. It tests the approach on another specimen without establishing transfer of the original coefficients, sheet identity or improved text recovery.

Codex AI agents implemented the method, fit the model and conducted the [separate locked assessment](assessment/README.md). This is internal validation. CT data came from the [Vesuvius Challenge PHerc.841 collection](https://scrollprize.org/data_browser/PHerc0841) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The results are derived measurements for noncommercial research.

## Surface test

The [separate 97-site surface study](surfaces/README.md) found lower mean texture correlation on all three meshes. On 93 eligible sites in 33 cubes, the fit was closer to the fine-scan texture at 32 sites against R2 and farther at 61. Against the atlas it was closer at 38 sites and farther at 55. These comparisons concern sampled texture, not the point criterion. Surface transfer should be reviewed on the intended mesh.