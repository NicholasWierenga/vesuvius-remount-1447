# PHerc. 1447 · Transfer to the 99 keV remount

**The direct map from the sharper 116 keV reconstruction improved on the tested routes through previously published maps.** On evaluation sites, the median discrepancy was **0.203 target voxels** for ScrollPhase and **0.495** for the best fixed combination of published maps by this measure. On reserve sites it was **0.212** and **0.512**, respectively. The original reconstruction also benefited from transfer through the sharper frame.

The new calibration pairs account for much of this result. A separate local spline fitted to those same pairs essentially tied the continuous field. See the [additional controls](../METHODS.md#additional-controls).

The comparison measures spatial interpolation within one scroll. A and B reconstruct the same 116 keV acquisition. C is a separate 99 keV acquisition after remounting. The two source analyses share target blocks and have different accepted matches. They should remain separate.

| Frame | Level-zero volume | Voxel pitch | ScrollPhase route |
|---|---|---:|---|
| B · sharper | 20261223155235 | 8.640 µm | B → C, primary |
| A · original | 20250521151220 | 8.640 µm | A → B → C, secondary |
| C · remount | 20261223111419 | 8.139 µm | Destination |

## Agreement with automated local matches

The FFT matcher estimates a local translation independently of the candidate predictions. Distance is the Euclidean separation between the mapped source point and the matched target point, in C voxels. Brackets give 95% intervals obtained by resampling height bands.

| Source and split | Accepted / planned | Median [interval] | P90 [interval] | P95 | Maximum | Over 1 / 2 / 4 voxels |
|---|---:|---:|---:|---:|---:|---:|
| B evaluation | 319 / 336 | 0.203 [0.181, 0.223] | 0.647 [0.466, 0.769] | 0.827 | 1.916 | 9 / 0 / 0 |
| B reserve | 175 / 192 | 0.212 [0.180, 0.232] | 0.483 [0.381, 0.596] | 0.679 | 1.012 | 1 / 0 / 0 |
| A evaluation | 332 / 336 | 0.361 [0.328, 0.384] | 0.795 [0.731, 0.922] | 0.979 | 2.356 | 17 / 2 / 0 |
| A reserve | 186 / 192 | 0.344 [0.309, 0.392] | 0.732 [0.659, 0.821] | 0.843 | 1.756 | 7 / 0 / 0 |

[Figure 1 · All runnable maps and the best original comparator at each site](registration.png)

The frozen comparison used the full ckchmod and scroll-relink remount maps. For B, each was preceded by one of three B → A mappings from HARMOS, Carryover or the scroll-relink affine. The affine followed by scroll-relink had the lowest median among these six compositions, **0.597** on evaluation and **0.579** on reserve. A further comparison picked whichever of the six happened to agree best at each site. That selection had medians of **0.402** and **0.372**. It requires the reference answer and cannot be used for new points.

The **averaged baseline** was added during development review. It averages the two A → C coordinate predictions before scoring, with the affine B → A step for sharper inputs. It gave the lowest median discrepancy among the runnable alternatives on both splits and both sources. The table below uses the within-site distance reduction, baseline minus ScrollPhase. Its median can differ from the difference of two medians.

| Source and split | Baseline median / P90 | Median reduction [interval] | ScrollPhase wins / losses | Range after dropping three consecutive bands |
|---|---:|---:|---:|---:|
| B evaluation | 0.495 / 1.097 | 0.268 [0.229, 0.311] | 287 / 32 | 0.242–0.285 |
| B reserve | 0.512 / 1.141 | 0.299 [0.232, 0.372] | 159 / 16 | 0.256–0.322 |
| A evaluation | 0.768 / 1.529 | 0.423 [0.362, 0.459] | 283 / 49 | 0.406–0.442 |
| A reserve | 0.853 / 1.425 | 0.427 [0.339, 0.495] | 168 / 18 | 0.405–0.460 |

Every height band had a positive median paired reduction for each source and split. Individual misses remain. Both evaluation maxima occurred at site 565 in band 8. The two A evaluation discrepancies above two voxels were both in that band. No high-discrepancy observation was removed.

[Figure 2 · All accepted discrepancies and rejected reference counts by height](height.png) · [Figure 3 · Within-site changes and paired wins](paired.png)

## Where the reference failed

The counts use the first applicable rejection flag. A missing reference leaves the map discrepancy unknown. Each map supplied a finite score at every eligible site.

| Source and split | Rejected | Boundary or small overlap | Weak peak | Ambiguous | Local disagreement |
|---|---:|---:|---:|---:|---:|
| B evaluation | 17 | 16 | 0 | 1 | 0 |
| B reserve | 17 | 14 | 1 | 2 | 0 |
| A evaluation | 4 | 1 | 1 | 1 | 1 |
| A reserve | 6 | 2 | 1 | 2 | 1 |

The sharper route lost 13 of its 17 evaluation references and 11 of its 17 reserve references in bands 12–15. Results for accepted matches alone may understate difficulty there. The frozen gates reject an integer peak at a search boundary or with fewer than 9,000 overlapping samples, integer or refined normalized correlation below 0.30 or 0.38 respectively, a peak gap below 0.055, or an octant correction at the 75th percentile above 0.75 voxel. No other flag was the first cause of rejection here.

## Intensity agreement on a common grid

The second check compares Pearson correlation at the same sampled source positions for every map, without requiring an FFT match. It keeps positive source intensities and requires all destinations to be in bounds. Destination zeros remain. A grid needs at least 100 shared samples and a standard deviation of at least 2 in each signal. Shared fractions include every attempted grid and sum sample counts before division.

| Source and split | Grids / planned | Shared / source samples | ScrollPhase median r | Baseline median r | Median paired change [interval] | Wins / losses |
|---|---:|---:|---:|---:|---:|---:|
| B evaluation | 334 / 336 | 227,847 / 238,782 (95.4%) | 0.8939 | 0.8790 | +0.0092 [0.0068, 0.0118] | 281 / 53 |
| B reserve | 190 / 192 | 128,538 / 135,594 (94.8%) | 0.8932 | 0.8754 | +0.0090 [0.0061, 0.0150] | 167 / 23 |
| A evaluation | 336 / 336 | 244,778 / 244,778 (100%) | 0.9190 | 0.9007 | +0.0189 [0.0159, 0.0218] | 269 / 67 |
| A reserve | 192 / 192 | 139,819 / 139,819 (100%) | 0.9245 | 0.8949 | +0.0171 [0.0125, 0.0207] | 164 / 28 |

Four B grids had too little common support. Evaluation sites 913 and 990 had 0 and 81 shared samples. Reserve sites 929 and 995 each had 0. None failed the contrast gate. Among B sites lacking an accepted FFT reference but retaining a usable grid, ScrollPhase had higher correlation at 10 of 15 evaluation sites and 11 of 15 reserve sites. The corresponding A counts were 3 of 4 and 4 of 6. These small subsets provide a limited check on selection.

## Uncertainty and scope

Each of the 24 height bands contributed 14 evaluation triples and 8 reserve triples. The displayed quantities pool eligible sites within each split. Each of 10,000 bootstrap draws sampled 24 whole bands with replacement and retained all eligible sites in each selected band. The same draws were used across methods. NumPy's default generator used seed 1447. Quantiles use linear interpolation and the interval endpoints are the 2.5th and 97.5th percentiles of the bootstrap estimates. The additional sensitivity check omitted each of the 22 possible three-band windows in turn.

These descriptive intervals capture sensitivity to the sampled heights. Adjacent bands can be correlated. The intervals do not capture uncertainty from model fitting, block selection, reference bias or transfer to other scrolls. The training and test blocks are disjoint within each frame, with heights interleaved throughout the sampled region. Existing maps helped select block neighborhoods and set the reference orientation. Some published methods may have used overlapping calibration inputs. In particular, the A block at reserve site 20 lies within a ckchmod training cube. Its A reference failed the local-disagreement gate. Its eligible B reference and both grid scores remain included.

The results support closer local agreement on this specimen. A strong match can select a neighboring winding. Geometry checks on transferred meshes address data integrity separately. These tests cannot establish sheet identity, physical ground-truth accuracy, ink detection performance or readable text.

## Replay and audit

Run the following from the directory containing these scripts. Replace the relative input path if the score tables are stored elsewhere. The four required inputs are `eval_errors.csv`, `eval_grid.csv`, `reserve_errors.csv` and `reserve_grid.csv`. No network access or CT arrays are required. The tested versions were Python 3.12.16, NumPy 2.5.5, Matplotlib 3.11.2 and Pillow 13.0.0.

```sh
python make_figures.py --input ../results --out rerun
python verify.py --input ../results --out rerun
```

`summarize.py` checks SHA-256 digests with LF line endings, site IDs, bands, coverage and both best-per-site calculations. `verify.py` uses direct replication of site rows to check all bootstrap intervals independently. It checks the matching JSONL files and sibling `sites.json` when available. The figures contain only derived scores. Raster output may vary with software and font versions.

- [Benchmark](benchmark.csv) lists all methods, including the best-per-site calculations with and without averaged maps. Positive paired changes favor ScrollPhase. The endpoints use opposite improvement directions.
- [Coverage](coverage.csv) and [exclusions](exclusions.csv) retain first rejection causes, grid support and site identifiers. The same site may appear once for each reconstruction.
- [Height bands](height_bands.csv) includes per-band counts, median changes and upper-tail checks. Band and site IDs are zero-based.
