# Where to inspect a PHerc. 1447 transfer

**Use this optional screen to prioritize inspection.** On the sharper reconstruction, evaluation sites flagged for review had a 90th-percentile discrepancy of **0.890 C voxels**, compared with **0.385** in the ordinary group. The screen missed the only reserve discrepancy above one voxel on that route. An ordinary result still needs a CT check wherever sheet identity matters.

This is a retrospective analysis of one scroll. The benchmark outcomes had already been reviewed. Training and development data alone supplied the new score, the comparison of candidate descriptors and the thresholds. The [analysis freeze](FREEZE.md) records the rule and usefulness tests before any new score was joined to evaluation or reserve outcomes. There was no retuning of the registration.

## Query a source point

Run from a checkout with the frozen ScrollPhase package importable. No image, network access or comparator download is required. Supply native level-zero XYZ coordinates. Use `20261223155235` for the sharper 116 keV reconstruction B and `20250521151220` for the original reconstruction A. Both map to remount C, `20261223111419`.

```sh
python confidence/query.py --source-id 20261223155235 --xyz 6236 3627 10018 --xyz 3559 4823 9835
```

The two examples are centers of illustrated CT sections. Their nearest B calibration anchors are 373.0 and 377.1 source voxels away. Their scores are **1.621** and **0.740** times the review threshold. Similar anchor distances can conceal different local behavior.

| Output | Interpretation |
|---|---|
| `review` | Score at or above the development upper quartile. Inspect the local alignment early. |
| `ordinary` | Below that threshold. Large discrepancies and failed reference matches still occur. |
| `outside` | At least one coordinate or calibration support guard failed. The output names the reasons and withholds a score ratio. |

The ratio measures **priority relative to a threshold**. It has no units and cannot be interpreted as a probability, a confidence interval or an error in voxels. Nearest anchor distances are ordinary Euclidean distances in each source frame. For original A points the tool also checks the predicted B coordinate. It rejects nonfinite or out-of-array source inputs. It does not test whether a point contains tissue, represents a valid winding or has usable target intensity.

## What the screen measures

The two fitting stages have 953 A → B and 4,429 B → C accepted calibration pairs. For each stage a five-fold cross-fit predicts omitted training landmarks using the original continuous fitting procedure before lattice sampling. The point score uses the median cross-fit miss among 24 nearby anchors multiplied by the square root of their relative neighborhood radius. The B distance metric doubles Z as in the underlying fit. A inputs combine both stages after unit conversion. The [development comparison](development_screen.csv) evaluated seven descriptors. The selected score had the highest smaller rank correlation across the two source types.

The audit scores each planned source block center, including failed references. The measured outcome is the frozen 3D distance at an accepted automated overlap match. These locations can differ inside a block. Using the exact overlap coordinates changed only 3 and 1 accepted assignments for B, and 5 and 1 for A, on evaluation and reserve respectively. Neither location supplies physical ground truth.

## Retrospective performance

Distances use C voxels of 8.139 µm. Every row includes all attempts. Review burden counts review plus outside. The two P90 columns use accepted references in the named groups only. The intervals resample all 24 height bands with replacement 2,000 times. Nearby bands can covary.

| Source and split | Review burden | Spearman ρ [95% interval] | Ordinary P90 | Review P90 | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|
| B evaluation | 90 / 336 | 0.438 [0.326, 0.526] | 0.385 | 0.890 | 0.505 [0.201, 0.718] |
| B reserve | 44 / 192 | 0.504 [0.367, 0.619] | 0.332 | 0.705 | 0.373 [0.181, 0.446] |
| A evaluation | 95 / 336 | 0.278 [0.146, 0.395] | 0.681 | 1.078 | 0.397 [0.105, 0.530] |
| A reserve | 46 / 192 | 0.345 [0.203, 0.476] | 0.659 | 0.878 | 0.218 [−0.003, 0.623] |

The A reserve interval includes zero. Both routes met the predeclared practical review criteria, but A has weaker evidence. The selected score exceeded simple baselines by rank correlation in each comparison. The improvement over local cross-fit misses alone was small on some splits.

| Descriptor, Spearman ρ | B evaluation | B reserve | A evaluation | A reserve |
|---|---:|---:|---:|---:|
| Height and radius | 0.017 | 0.022 | 0.060 | 0.162 |
| Nearest anchor | 0.122 | 0.168 | 0.089 | 0.164 |
| Neighborhood radius | 0.233 | 0.320 | 0.245 | 0.236 |
| Local median cross-fit miss | 0.405 | 0.469 | 0.226 | 0.302 |
| Selected combination | 0.438 | 0.504 | 0.278 | 0.345 |

**Large misses remain.** Entries below count discrepancies strictly over one voxel among accepted references. Failed references stay separate. The largest evaluation discrepancy for each source occurred outside the screen at site 565, reaching 1.916 B-route and 2.356 A-route target voxels. Site 571 on the original route was ordinary despite a discrepancy of 2.139.

| Source and split | Ordinary >1 / scored | Review >1 / scored | Outside >1 / scored | Worst ordinary, site | FFT failures, ordinary / review / outside |
|---|---:|---:|---:|---:|---:|
| B evaluation | 3 / 231 | 4 / 83 | 2 / 5 | 1.535, 351 | 15 / 2 / 0 |
| B reserve | 1 / 136 | 0 / 37 | 0 / 2 | 1.012, 155 | 12 / 5 / 0 |
| A evaluation | 5 / 239 | 10 / 85 | 2 / 8 | 2.139, 571 | 2 / 2 / 0 |
| A reserve | 3 / 140 | 4 / 43 | 0 / 3 | 1.352, 88 | 6 / 0 / 0 |

All four excluded intensity grids belonged to ordinary B sites. Reference failure, low contrast and choosing the wrong sheet remain separate risks. The [stratum table](strata.csv) reports failure reasons, eligible grid correlations, tails at 0.5, 1 and 2 voxels, and calibration checks. [Point rows](audit_sites.csv) retain all attempts. [Comparator results](comparison.csv) include uncertainty and sensitivity to the exact match location.

## Which numerical context transfers?

The development review-group P90 for B was 1.275 C voxels. It covered **97.59%** of evaluation observations and **100%** of reserve observations, above the frozen 97.5% ceiling. The B query therefore withholds numerical discrepancy ranges. The development fraction over one voxel was 19.0% in this group, versus 4.8% on evaluation and zero on reserve. Even a useful ordering can give a misleading absolute risk estimate.

For A, development ordinary and review P90s were 0.716 and 1.151 C voxels. They covered 91.2% and 94.1% on evaluation, then 92.9% and 95.3% on reserve. The half-voxel frequency check also passed. Queries show historical development summaries for these two groups only. None of the displayed quantities provides an individual guarantee. See the [decision record](decision.json).

## Transferred meshes

The [mesh summary](mesh_priority.csv) covers all six original A grids transferred into C. It recovers source coordinates from the stored C vertices and ranks the A → C route. This does not calibrate inverse transfer. It found **22,522 review**, **89 outside** and **268,853 ordinary** vertices among 291,464 valid stored positions. All 89 outside vertices belonged to segment 20250703025628 and exceeded the development maximum for normalized nearest-anchor distance. The grids overlap and the counts cannot be converted to independent tissue area or a defect count.

The [source-coordinate check](mesh_sensitivity.csv) found identical tier assignments at every valid vertex when rerun on the actual source meshes. Scores can still jump slightly at neighbor swaps. The largest absolute change was 0.00332 in the raw score on w060, where the 24th and 25th B neighbors exchanged order. At B evaluation site 980, an exact tie between those neighbors permits two scores. Both give ordinary priority.

```sh
python confidence/mesh_support.py --transferred transferred --out review_tables --per-vertex
```

The optional per-vertex tables use zero-based row and column, preserving the original indexing and omitting holes. Add `--source-mirror local_mirror` to compare against originals under `local_mirror/PHerc1447/segments`. The input TIFFs remain untouched.

## Reproduction

Use Python 3.12, NumPy 2.5.5 and SciPy 1.18.1 with the frozen model. The mesh command additionally requires tifffile and the codecs for the supplied files. The scripts use at most two computational threads. The ordinary query and audit need no refitting.

```sh
python confidence/verify.py
python confidence/audit.py --results results --out support_replay
```

The verification recomputes distances by all-pairs search and checks scores, rank correlations, coverage, failure counts, mesh totals and output guards. For a fresh cross-fit, copy `confidence/development.csv` into a new `training_replay` directory and run the following.

```sh
python confidence/calibrate.py --training calibration --out training_replay
```

To reconstruct the development extract from the original measurements instead, add `--dev-reference path/to/dev-v1.jsonl --dev-scores path/to/dev_errors.csv`. These two extra input files are optional. The supplied [anchors](anchors.csv) and [development extract](development.csv) are sufficient for routine use. The shipped files have frozen LF-normalized checksums. Neighbor tie resolution, BLAS and floating-point versions can affect a rebuild.

Derived from Giorgio Angelotti et al., Vesuvius Challenge, *CT Scans of Herculaneum Papyri* (2026). [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447) · [Data credit](https://scrollprize.org/data#how-to-cite) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes comprise cross-fitted calibration residuals, neighborhood measures, summary statistics and numerical inspection priorities.
