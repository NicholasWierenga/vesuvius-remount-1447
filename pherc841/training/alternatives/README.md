# Replay the PHerc. 841 development comparison

Run these optional commands from `pherc841/` in the training environment with Python 3.12, NumPy and SciPy. The comparison reads five training match logs and two development match logs. The wrapper uses the training implementation of `model841.py`, so launch it as a separate Python process. It does not load the deployed model, images, a pilot or any assessment split.

## Prepare only the four registration records

If you already used the assessment setup, point `--records` at its existing `records` directory. The verifier checks all four SHA-256 digests. It reads no other records. Omit `--records` when `PHERC841_CACHE` is set to the parent of that directory.

```sh
python training/alternatives/records841.py --records ../../pherc841-work/cache/records --fetch
python training/alternatives/records841.py --records ../../pherc841-work/cache/records
```

Only `--fetch` allows network access. It retrieves absent files and refuses to overwrite an unexpected record. The four filenames and pins are shared with the assessment setup. These are public metadata records. Keep the local files private. The comparison uses their mathematical transform parameters only.

## Run the fixed panel

Each argument after `--train` and `--dev` is a directory containing the matching pipeline's `matches.jsonl`. The paths below use the completed groups in the [training workflow](../README.md#acquire-and-match). Substitute your own paths when needed. Use the original attempt order, including rejections. Training ID intervals are [0,96), [96,576), [576,1200), [1200,1700) and [1700,2268). Development intervals are [0,72) and [72,192). The runner checks the roles, attempt counts, accepted counts and ordering before fitting. It expects 1,513 admitted training records and 135 admitted development records. Those checks cannot establish the origin of arbitrary user-provided logs.

```sh
python training/alternatives/compare841.py --records ../../pherc841-work/cache/records --train ../../pherc841-work/calibration/final-train1 ../../pherc841-work/calibration/final-train2 ../../pherc841-work/calibration/final-train3 ../../pherc841-work/calibration/final-train4 ../../pherc841-work/calibration/final-train5 --dev ../../pherc841-work/calibration/final-dev1 ../../pherc841-work/calibration/final-dev2 --out ../../pherc841-work/development.json
python -B -m pytest -q -c training/pytest.ini training/alternatives/test_development.py
```

Use a new output path. The report records aggregate scores, attempted ranges, exclusion counts and input digests. Fitted fields stay in memory. Exact reproducibility can depend on NumPy, SciPy and BLAS versions. The tests exercise synthetic inputs and fake metadata without downloading anything.

## Interpreting the report

- `dev.forward` compares survey D0 coordinates with matched fine F0 coordinates. Errors are in F0 voxels, 2.403 µm each. For survey position x and estimated D0 shift s, the reference is the full official R2 map applied to x + s.
- `dev.reverse` maps those same F0 positions back to D0. Errors are in D0 voxels, 9.366 µm each. In either direction `above4` uses four **destination** voxels. Its physical cutoff changes with direction.
- `wins_r2` and `wins_atlas` use the frozen scorer's threshold of 1e−7 destination voxel. `gain_r2` and `gain_atlas` are median paired reductions in discrepancy. Positive values favor the named method.
- `r2` and `atlas` apply both the affine and the direction-specific nonlinear correction. `r2_linear` omits the correction. `blend` averages the two full predicted positions in each direction. `yuichi` and `hagh` are fixed affine comparators.
- The training panel reuses `develop841.panel` for `translation`, `affine`, `kernel`, `spline640`, `spline448`, `spline320` and `spline224`. These use `clip((NCC / 0.9)^4, 0.1, 1.4)`. The three RBF arms `rbf2_0.15`, `rbf1_0.03` and `rbf1_0.15` pass the original NCC to `field.rbf841.fit` with the indicated Z scale and smoothing, radius 1,500 and shift cap 3.
- `iso` and `long` use `fit841.training`, `CANDIDATES`, `GRID` and the projected Matérn field from `kernel841.discretize`. Both apply the correction in D0 before the official nonlinear map. No weights are retuned here.

These 18 methods reuse development correspondences used during screening. The comparison describes the accepted matches and does not score a withheld sample. The optional replay excludes the earlier exploratory Gaussian-process sweep.

## Source records

| Key | Source and terms |
|---|---|
| `r2` | [Official R2 transform](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json), [Vesuvius Challenge PHerc. 841](https://scrollprize.org/data_browser/PHerc0841), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `atlas` | [ericnyt’s fixed nonlinear map](https://github.com/ericnyt/vesuvius-volreg-130-atlas/blob/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/transforms/PHerc0841/20260319124803-to-20250821151531-r2/fit/transform.json), [upstream license](https://github.com/ericnyt/vesuvius-volreg-130-atlas/blob/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/LICENSE) |
| `yuichi` | [yuichi916’s affine](https://github.com/yuichi916/vesuvius-9um-vs-2p4um/blob/8cea1b57ab014e7add46fbbc7784cecab59fcfda/transforms/pherc0841_2p403_to_9p366.json), [upstream license](https://github.com/yuichi916/vesuvius-9um-vs-2p4um/blob/8cea1b57ab014e7add46fbbc7784cecab59fcfda/LICENSE) |
| `hagh` | [hagh04’s two catalogue matrices](https://github.com/hagh04/vesuvius-volume-align/blob/bf97380ab6bc77fed0927e3366cf658eac7c8b2b/results/validation/PHerc0841_20260319124803-to-20250821151531.volume_transforms.json), [upstream license](https://github.com/hagh04/vesuvius-volume-align/blob/bf97380ab6bc77fed0927e3366cf658eac7c8b2b/LICENSE) |
