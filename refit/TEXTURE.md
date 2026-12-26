# A stronger comparison on six real meshes

The [original fixed-location texture study](../texture-study/README.md) sampled 256 stored vertices per mesh in the original scan A, for 1,536 total. Its two strongest previously tested remount routes shared one B→C field. The new comparison supplies a second **direct** B→C fit using scroll-relink. The [scope note](TEXTURE_PLAN.md) records that the editor's results were already known when this check was implemented.

For each fixed 9 × 17 × 17 cuboid, HARMOS maps all 2,601 A locations into B. On exactly those B coordinates, the inverse scroll-relink spline and the Remount field each predict a position in C. The source is the same trilinearly sampled A cuboid for both comparisons. A fixed bandpass in the two tangent directions leaves 9 × 11 × 11 samples for a single normalized cross-correlation. We did not adjust the positions, fit a local shift or discard weak correlations. Each location is a paired observation. Each mesh contributes one sixth to the overall mean.

| Original mesh | HARMOS + direct refit | HARMOS + Remount | Difference |
|---|---:|---:|---:|
| 20250702235910 | .704977 | .716639 | +.011662 |
| 20250703025628 | .725703 | .746662 | +.020959 |
| 20250703034159 | .703833 | .710964 | +.007131 |
| 20260928183143 w058 | .697938 | .713211 | +.015273 |
| 20260928183144 w060 | .686385 | .697919 | +.011533 |
| 20260928183145 w062 | .691267 | .704113 | +.012846 |
| **Equal-mesh mean** | **.701684** | **.714918** | **+.013234** |

The strongest public coordinate average in the original comparison reached .646493. The direct refit improved it by +.055191, with a simultaneous band of +.048506 to +.061875. The complete Remount route from A gave .711024, an advantage of +.009340 over the HARMOS + direct refit route (+.006409 to +.012270). The .714918 hybrid uses HARMOS for the first step. Its performance cannot be attributed to the Remount A→B model.

## Sensitivity to support and analysis

For the two arms with a shared HARMOS step, the comparison is HARMOS + Remount minus HARMOS + direct scroll-relink. The largest loss at an individual site was .18523. The [complete aggregate](texture_summary.json) contains results by mesh, leave-one-mesh ranges, cell-weighted means, positive and negative counts, and both resampling grids. The filename key `V` denotes the bandpass on all planes. The `T` endpoint averages depth before filtering. The `raw` endpoint uses unfiltered 3D intensities.

| Population or endpoint | Used | Mean difference | Simultaneous 95% band | Improved / worse |
|---|---:|---:|---:|---:|
| Original, V | 1,536 | +.013234 | +.010704 to +.015764 | 1,042 / 494 |
| Original strict separation, V | 1,208 | +.012271 | +.009506 to +.015036 | 799 / 409 |
| Excluding native fit overlaps, V | 1,534 | +.013257 | +.010730 to +.015784 | 1,042 / 492 |
| Strict and no native overlap, V | 1,206 | +.012299 | +.009561 to +.015038 | 799 / 407 |
| Original, T | 1,536 | +.010574 | +.007626 to +.013523 | 922 / 614 |
| Original, raw | 1,536 | +.007118 | +.005456 to +.008780 | 1,057 / 479 |

These bands use 2,000 paired resamples of occupied 256³ A cells, preserving joint multiplicity across overlapping meshes. The maximum absolute standardized deviation over the three additional comparisons is computed separately in each row. For the original population with 512³ cells the band was +.010177 to +.016291. There is no multiplicity adjustment across this larger collection of analyses. Exclusion of native overlaps leaves coarse previews, nearby anatomy and dependence on historical public maps. The main comparison retains even the two sites affected by those overlaps.

## What was replayed

The clean replay started from the 24 pinned source mesh files, the frozen public calibrations and local cached CT. [The published code](../texture-study/run_image.py) regenerated the original selection, coordinates, 46,080 scores and summaries. The original per-site scores matched exactly. The regenerated summary matched the published JSON. The subsequent [direct replay](direct_texture.py) regenerated the A grids, verified the shared HARMOS B coordinates and the Remount hybrid coordinates, and sampled both C fields again. Each of the three hybrid endpoints matched all stored scores exactly. The 1,536 direct bandpass scores matched an independent upstream `Bend.backward` calculation to within 1.34 × 10⁻¹².

Each route used 3,995,136 spatial positions. The direct field's largest component extent was 12.738 native C voxels. All 3,096 C blocks in the bounding boxes of the new direct samples were already contained in the original 5,191-block C acquisition plan. The original CPU replay took 152.3 seconds with cached CT. The additional paired texture replay and summaries took 122.7 seconds on this host. These are individual wall times, excluding acquisition and registration, with other work running.

Follow the [reproduction commands](REPLAY.md) for both steps. No fit coordinates, raw CT or per-site correspondence data are included here.
