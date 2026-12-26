# Do the transferred surfaces line up with the fine scan?

**The frozen predictor did not improve the primary surface measurement.** Its average texture correlation was lower than both public nonlinear registrations. The same direction appeared on each of the three PHerc. 841 meshes. The fitted map can perform differently on a volume-block registration test. A point match in a volume does not guarantee better texture agreement along a particular surface.

This module compares local CT measurements at the **same original survey vertices**. The published fine meshes were transferred from the survey with the official revision-2 registration (R2). R2 reproduces all 108,731 defined coordinates at float32 precision. This checks coordinate conventions and serialization. Those fine vertices cannot independently verify which winding is correct.

[Recompute the results](#reproduce) · [Selection and scoring rules](PLAN.md) · [Annotated examples](sections/README.md) · [Export a grid](grids/README.md) · [Sources, changes and rights](provenance/SOURCES.md)

## The 97-site test

We measured alignment at a fixed location, without moving a patch to find a better match. Each method maps every sample in a 9 × 17 × 17 patch individually. The primary score V is signed normalized correlation after bandpass filtering along the two surface tangents. It gives each of the three grids equal weight. Higher is better. [Exact filter and thresholds](stability/README.md)

| Outcome | Matched sites | Full R2 | 297-anchor atlas | Frozen predictor |
|---|---:|---:|---:|---:|
| **V, prespecified primary** | **93** | **.66084** | **.65658** | **.64868** |
| V, positive interpolation support | 69 | .65985 | .65484 | .64660 |
| V, outside either public fit neighborhood | 60 | .69118 | .68757 | .67769 |
| Raw patch correlation | 93 | .86223 | .86298 | .86368 |
| Normal-ray correlation | 94 | .88212 | .88370 | .88396 |
| Normal-ray correlation, positive support | 85 | .88338 | .88565 | .88511 |

The three nonlinear methods retained the same 93 texture sites. Three attempts failed the contrast requirement and one had a nonpositive sample. The predictor won 32 of 93 comparisons against R2 and 38 against the atlas. The paired differences in V were −.01216 versus R2 and −.00790 versus the atlas. Joint descriptive 95% intervals were [−.02121, −.00311] and [−.01695, +.00115]. The rule required positive lower bounds against both controls and retention of every usable site. It failed.

![Paired changes in surface texture across all three grids](sections/evidence/change.png)

Each dot averages a grid's sites within one survey cube. Cubes can contain vertices from more than one grid. The bootstrap resamples the 33 occupied 256³ survey cubes jointly across all methods and grids, with 10,000 draws. This is descriptive uncertainty for one specimen. The 194 distinct image blocks shared no addresses, assigned cubes or decoded payloads with training or development. Neighboring blocks can touch. [Allocation and statistical checks](qa/README.md)

**Interpretation.** The small positive raw and normal correlations relative to R2 did not carry over to in-plane texture. The 86 accepted R2-centered lag references gave median absolute normal residuals of 1.246 µm for R2, 1.142 µm for the atlas and 1.237 µm for the predictor. The reference searches along one axis oriented by R2. It can miss tangential error or lock onto another layer. Only five sites supplied a coherent competing crest for the separate switch diagnostic. The test cannot establish anatomical identity, native 2.403 µm accuracy, ink quality or legibility. [Profile results](profiles/RESULTS.md) · [Known false matches](profiles/CONTROL.md)

## What can change a result

- **Coordinate convention.** Map native fine XYZ centers to the mean-downsampled level by `F2 = (F0 + 0.5) / 4 − 0.5`. Simply dividing by four shifted all three methods, lowered every mean V and reversed their order relative to the predictor. The prespecified convention stays fixed.
- **Mask boundaries.** A synthetic constant slab with a shared zero background can give high correlation. The [pre-score sensitivity](SUPPORT.md) requires all interpolation neighbors of positive weight to be positive at every sample in every compared map. This removes the simplest shared boundary artifact. A nonzero pedestal and repeated layers can still fool it.
- **Proximity to earlier fits.** The prespecified exclusions covered R2 points and public holdout centers. A later descriptive check excluded sites within 160 voxels of either public fit in either frame. This left 61 sites and 60 common texture measurements. The correction weight was effectively full at 96 of 97 selected centers. There was no meaningful unsupported subgroup. [Taper and footprint audit](provenance/README.md)
- **Geometric support.** Original TIFXYZ holes stay distinct from negative Z and out-of-field positions. R2 leaves 1,104 mapped vertices outside the native fine volume and 8 more outside the level-2 center range. The predictor loses three supported centers and gains none. Its median displacement from R2 was 2.150 µm across the 108,731 vertices. Displacement measures a change to the coordinates, not an accuracy gain. [Coverage](evidence/geometry/coverage.csv) · [Transitions](evidence/geometry/support.csv) · [Displacements](evidence/geometry/displacement.csv)

The [first available sections](sections/evidence/first.png) are shown separately from the [selected lowest and highest changes](sections/evidence/extremes.png). These are CT cross-sections with calibrated axes. Purple denotes unsupported positions. They are adapted from [Vesuvius Challenge PHerc. 841](https://scrollprize.org/data_browser/PHerc0841), ESRF Grenoble and Biblioteca Nazionale di Napoli, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Credits and transformations](provenance/SOURCES.md)

## Reproduce

Run all commands below from `pherc841/` in its Python environment. The examples use `../../pherc841-work/`, beside the repository. Supply fresh output folders. Keep generated meshes, CT excerpts and per-site arrays local.

**Numerical audit, offline.** This path needs no model, downloads or CT data. It checks the [97 numerical records](evidence/scores.json), recomputes the complete paired summary, bootstrap intervals, mask checks and [reference table](evidence/summary.csv), and writes machine-readable results. Survey positions are represented by their containing cubes for resampling. Exact vertices and sample geometry are regenerated only by the native replay.

```sh
python surfaces/audit.py ../../pherc841-work/surface-summary
python -m surfaces.stability.leverage surfaces/evidence/scores.json
python -m pytest -q surfaces
```

**Native replay.** The default cache is `cache/pherc841` below the current working directory. Set `PHERC841_CACHE` to override it. Geometry records live under `records/`, mesh inputs under `meshes/`. An explicit `--meshes` path or `PHERC841_MESH_CACHE` can select another verified mesh cache. First prepare the shared maps and coordinate grids. The second command below only checks coordinates, site identity and roles.

```sh
python assessment/prepare841.py --fetch
python surfaces/replay_surface.py ../../pherc841-work/draw --fetch-meshes --geometry-only
python surfaces/replay_surface.py ../../pherc841-work/surface-run --plots
python -m surfaces.provenance.taper --sites ../../pherc841-work/surface-run/sites.json --rows ../../pherc841-work/surface-run/rows.json
```

The third command reads the 194 approved blocks through the shared role-restricted reader. The original run used 26,972,056 compressed payload bytes, excluding indices. There were no missing payloads or decoded all-zero blocks. The replay checks every decoded block against [its SHA-256](evidence/blocks.csv), recomputes all methods and checks the retained measurements. With a prepared cache omit fetch options and set `PHERC841_OFFLINE=1` to disable native block requests. `--model-dir` and `--parameters` select the trusted predictor package and manifest, defaulting to `pherc841/` and its `model.json`. Use `--jobs 2` for at most two concurrent block readers. Preserve the exact published comparison for verification.

`main` rows in the CSV compare R2, atlas and the predictor on their common support. `all` adds the three affine controls. The suffix `positive` requires the stricter positivity rule. `canonical_intersection` and `F0/4` use matching sites under both conventions. Lag errors in the CSV use F2 voxel units, one step is 9.612 µm. `wins_for` identifies the method whose wins are counted. The extra overlap and arithmetic-midpoint diagnostics are supplementary. See [study locks](LOCKS.md).

AI coding agents implemented this analysis and its automated checks. There was no human anatomical adjudication or native application trial. The software makes no scan edits.
