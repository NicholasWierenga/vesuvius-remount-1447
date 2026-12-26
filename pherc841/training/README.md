# Reproduce the PHerc. 841 fit

These optional commands replay a spatially partitioned training and development study. They do not modify the released weights. Point inference needs only the public R2 record and the [root package](../README.md). The [assessment](../assessment/README.md) owns the independent evaluation and reserve.

## Environment and inputs

Start in `pherc841/` with CPython 3.12. The examples put private work in `../../pherc841-work/`, beside the repository. Reserve separate directories for each replay. The parent repository already contains `calibration/` and `refit/` for PHerc. 1447. The reference system used Windows, CPython 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. Use the supported project dependencies in a new virtual environment. Set `PHERC841_CACHE` to a private absolute path for records and images. The default is `cache/pherc841` under the working directory. Choose a fresh directory for `--work` and separate, unused outputs. Keep native inputs, coordinate and calibration logs local under the [data terms](../SOURCES.md).

```sh
python -m pip install -r requirements.txt
python assessment/prepare841.py --fetch
python -B training/run841.py check
python -B -m pytest -q -c training/pytest.ini training
```

The preparation helper verifies the six public geometry records used by the wider study. Training uses the R2 mathematical map and the geometry envelope from the plan. The official holdout correspondences do not enter fitting. For a training-only cache you can instead fetch just `map_transform.json` with the [root command](../README.md#first-query). The selection check uses no CT. It verifies the exact [protocol](../assessment/PLAN.md) bytes and the order of 2,268 training and 306 development pairs. We used only the first 192 development pairs. See [acquisition details](ACQUISITION.md).

## Acquire and match

```sh
python -c "from pathlib import Path; Path('../../pherc841-work').mkdir(parents=True, exist_ok=True)"
python -B training/reproduce.py train --work ../../pherc841-work/calibration --fetch
python -B training/reproduce.py dev --work ../../pherc841-work/calibration --fetch
python -B training/reproduce.py logs --work ../../pherc841-work/calibration --out ../../pherc841-work/attempts.csv
```

The first two commands request assigned blocks only, one 64³ block at a time. They can take several minutes and thousands of HTTP requests. Omit `--fetch` for offline use with a populated cache. If `PHERC841_OFFLINE=1` is set, even an explicit fetch will stay offline. Each batch writes a selection, reads and outcomes. The subsequent `final-*` directory contains the match records including failures. Existing completed groups are reused. Use a fresh directory if a journal is interrupted or settings differ. Do not cherry-pick replacements for failed matches.

The [attempt log](evidence/attempts.csv) has all 2,460 attempts. Replaying the published selection order maps the per-role IDs to actual block pairs. The log omits raw addresses and CT. Local JSONL retains the detailed positions and rejected diagnostics. The project logged 3,962 unique training blocks and 341 development blocks, with 668 all-zero decoded blocks overall. Sparse absence can decode to the same array as stored zeros. On the original run, 13,861 logged calls included repeat reads during development and validation. That total is not the number of unique network requests.

| Role | Attempted | Sparse D | Sparse F | Match exclusions | Accepted |
|---|---:|---:|---:|---:|---:|
| Training | 2,268 | 574 | 75 | 106 | 1,513 |
| Development | 192 | 43 | 6 | 8 | 135 |

A sparse block has fewer than 4,096 positive voxels. When D failed, F was not requested. The other training exclusions were 50 insufficient support, 23 flat signals, 21 low correlations, nine scale disagreements, two large shifts and one search-radius failure. Every accepted record used positive-weight trilinear corner checks and an eroded mask in both images. A flat, masked constant source is insufficient evidence of a match. Periodic layers can still produce a confident correspondence on the wrong winding.

## Fit and regenerate

```sh
python -B training/reproduce.py fit --work ../../pherc841-work/calibration --out ../../pherc841-work/refit
```

This path accepts five ordered train groups only. The original 1,513 accepted matches and all excluded IDs are checked. It writes an internal calibration file, four numerical arrays and a deployment index under `../../pherc841-work/refit/deployment`, then compares those files with the root deployment. [The recorded refit](evidence/refit.json) regenerated every component byte for byte on the reference machine. Library versions and floating-point environments may affect exact reproduction. Inspect `comparison.json` if the command reports a mismatch. Keep the original matched artifact for the locked study.

Each F location is obtained through the full nonlinear R2 map. The local fit adjusts the mapped position using positive-contrast normalized differences of Gaussians at survey scales 1.45 and 0.7 against a 3.4-voxel background. The solver estimates the displacement on the fine working grid and converts it to a D0 correction by the local derivative and a final point update. It checks support after each shift. The training fit is zero-mean Matérn 3/2 kernel ridge regression with a 768 D0 voxel length and diagonal observation variance `0.5 × clip((0.9 / NCC)^4, 0.25, 8)`. The posterior mean is evaluated on 160-voxel knots and prefiltered to cardinal cubic coefficients. A compact support lattice, three-voxel cap and derivative check limit extrapolation. No surface scores, atlas coefficients or independent references enter this field.

[The root API](../WEIGHTS.md) evaluates the already realized coefficient and support grids. The separate `training/model841.py` is an internal serializer for a fitted field, including its training sites. Launch the commands as separate processes so that module cannot shadow the ordinary deployed predictor.

## Development comparisons

```sh
python -B training/alternatives/compare841.py --train ../../pherc841-work/calibration/final-train1 ../../pherc841-work/calibration/final-train2 ../../pherc841-work/calibration/final-train3 ../../pherc841-work/calibration/final-train4 ../../pherc841-work/calibration/final-train5 --dev ../../pherc841-work/calibration/final-dev1 ../../pherc841-work/calibration/final-dev2 --out ../../pherc841-work/development.json
python -B training/reproduce.py grid --work ../../pherc841-work/calibration --out ../../pherc841-work/grid
```

These commands require the four comparator records, available through the assessment preparation step above. The [alternative methods](alternatives/README.md) include both nonlinear maps, their equal-weight positional mean, the bare official affine, two published affine controls, constant and affine corrections, a local weighted kernel, four smoothed splines, three thin-plate fits and two projected Matérn fits. The [comparison](evidence/comparisons.json) and [deployed model](evidence/deployed.json) reports contain both directions and a separate development pilot. The portable 18-method replay covers the 135 development matches. It reproduced their numerical summaries in both directions. The [36 exploratory variants](evidence/screen.json) used the same development data and include the separate pilot. Their direct predictions precede the final projection and compact taper. Selection and retesting on these data preclude treating them as independent validation.

The [common-grid calculation](evidence/grid.json) retained pairs with image support regardless of local shift acceptance. It skipped the 49 pairs dropped by the acquisition filter, which appear as missing input to the grid scorer. Of 192 attempted sites, 137 passed the ordinary grid checks and 135 passed a second check requiring positive interpolation taps for all methods at shared locations. On these latter sites the median raw Pearson correlation was 0.89484 for the selected fit, 0.87898 for R2 and 0.88527 for the atlas. The paired median increase versus R2 was 0.00354. The independent study uses a separate reference procedure and its own exclusions.

The [development discussion](../DEVELOPMENT.md) explains tail failures and alternatives that did better on individual metrics. See [point and surface results](../RESULTS.md) for operating limits.
