# PHerc. 841 registration assessment

The fitted map came closer to automated local CT correspondences on both held-out samples. **The separate surface test failed.** Across three grids and 93 eligible surface sites, the fitted map's average bandpass texture correlation fell to 0.64868, compared with 0.66084 for official R2 and 0.65658 for the atlas. See the [surface results](../surfaces/evidence/summary.csv) before using the point scores to guide a mesh transfer.

The study fit a **new field for PHerc. 841**. It tests the approach on a second specimen. The coefficients are specific to the survey and partial zoom named in [the plan](PLAN.md). The spatial split, method lock and independent scoring are documented in [access and verification](GOVERNANCE.md).

| Point test | Accepted / attempted | Fit median / P90 | Official R2 | Atlas | Fit closer than R2 |
|---|---:|---:|---:|---:|---:|
| Evaluation | 95 / 144 | 1.577 / 4.389 | 2.017 / 6.343 | 1.742 / 6.115 | 69 / 95 |
| Reserve | 67 / 96 | 1.766 / 3.751 | 2.049 / 4.284 | 2.109 / 4.055 | 46 / 67 |

Distances use zoom level-zero coordinates (F0, 2.403 µm per voxel). The image comparison used the 9.366 µm survey and **9.612 µm zoom level 2**. A coordinate discrepancy below one working voxel carries no guarantee of native-resolution accuracy or sheet identity. Neither split had a single accepted pair with fully positive 64³ inputs in both scans. Local confirmation plus complete positive grids retained 50 and 40 matches. The reserve interval against R2 then included zero.

[Full results, uncertainty and counterexamples](RESULTS.md) · [Study design and controls](SELECTION.md) · [Data and software credits](SOURCES.md)

![All accepted point comparisons against the nonlinear official map, with paired reductions and all comparison methods](transfer841.png)

## Offline verification

Start in `pherc841/`. The examples write new files under `../../pherc841-work/`, beside the repository. Substitute another private directory if needed. Use Python 3.12 and the package dependencies. The numerical audit needs only NumPy and SciPy. The figure also needs Matplotlib. The report generator uses the standard library. For a standalone copy, use the parent of this folder as the working directory and substitute its actual folder name for `assessment`.

```sh
python -c "from pathlib import Path; Path('../../pherc841-work').mkdir(parents=True, exist_ok=True)"
python assessment/validate841.py
python -c "from pathlib import Path; import runpy; same = runpy.run_path('assessment/report841.py')['report']() == Path('assessment/RESULTS.md').read_text(encoding='utf-8'); print('Report matches', same); raise SystemExit(int(not same))"
python assessment/figure841.py --scores assessment/evidence --out ../../pherc841-work/local-chart.png
```

The validator checks four known displacements on synthetic texture, saved output digests, exclusions, all 170 method rows in 26 split and endpoint groups, and 110 paired intervals. It physically repeats site rows from each resampled height band. This provides a separate check on the weighted order statistics used for scoring. No images, model or public transform download is needed for this step. The second command regenerates the [point report](RESULTS.md) in memory and checks the supplied text. To write a copy, use `python assessment/report841.py --out FILE` with a fresh private path. The relative links in the copy assume the layout of `assessment/`. Read it alongside the surface study in the combined project.

## Reproduce the geometric split and control maps

The default scratch folder is `cache/pherc841` under the current working directory. To share a cache across the study, set `PHERC841_CACHE` to an absolute path before starting Python. Keep that folder outside any release. No requests are made on import. The first command below downloads six pinned public geometry files into `records/`, totaling 639,315 bytes. Omit `--fetch` to check existing files. A change in a source digest stops the program.

```sh
python assessment/prepare841.py --fetch
python assessment/seal.py
python assessment/access841.py
python assessment/preflight.py
```

The geometry check regenerates the evaluation, reserve and development draws and compares their exact bytes with the manifests. The access check reconstructs role assignments and gaps from archived indices. Preflight independently computes the full splines in both directions, verifies the geometry guards and tests signs, masks and interpolation on synthetic data. These three commands use no native CT.

## Replay the model and native images

After preparing the public records, use the first command for a point replay. For the full replay use the second command followed by the third. Choose fresh output directories. The first recomputes seven point predictions on every accepted match, plus the 43 previously published diagnostic units. The second also repeats FFT search, raw correlation, positive-support checks, height summaries and all paired intervals from native blocks.

```sh
python assessment/replay841.py --out ../../pherc841-work/local-points
python assessment/replay841.py --full --fetch --out ../../pherc841-work/local-native
python assessment/validate841.py --scores ../../pherc841-work/local-native
```

Without `--fetch` the native replay needs an existing cache. Set `PHERC841_OFFLINE=1` to disable downloads in these assessment scripts. The full replay reads 480 block addresses and their shard indices by HTTP byte range, about 57.1 MB cached including indices. These are the allocated D0 and F2 inputs, including sparse blocks. No full zoom level-zero image or complete volume is requested. A missing or mismatched input fails reproduction. Keep the original logs intact.

The defaults are `model841.py` and `model.json` in `pherc841/`. For a separate predictor tree, supply `--model-dir PATH` and optionally `--parameters FILE`. The loader must expose `load_model(path).forward(xyz)` for absolute float64 N × 3 survey points. Shared helpers use XYZ voxel centers and native block indices, with ZYX array storage. For example, `pair841.prior(points)` is the full R2 D0 → F0 prediction, `pair841.f2(values)` converts F0 to the F2 working frame and `controls841.predictions(points, model)` returns all grid maps. Use `controls841.evaluate(controls841.ATLAS, points, inverse=True)` for F0 → D0. The point-only public mean averages the two full F0 predictions after evaluation.

## What the evidence contains

- [Evaluation](evidence/eval_sites.json) and [reserve](evidence/reserve_sites.json) list every scheduled pair. Key each row by `role` and zero-based `site`, with `band` in 0–11. `D` and `F` are block indices for D0 and F2.
- [Evaluation match records](evidence/eval_matches.jsonl) and [reserve match records](evidence/reserve_matches.jsonl) include decoded hashes, midpoint coordinates, FFT quality statistics and rejection flags. Only `status == "ok"` supplies a scored point. A rejected peak may still have estimated coordinates for diagnosis.
- [Evaluation scores](evidence/eval_scores.csv) and [reserve scores](evidence/reserve_scores.csv) store support, status and common-grid diagnostics for every attempt. `*_F0` denotes point distance. `*_r` denotes grid correlation. `*_all` records per-map complete-grid eligibility. Empty cells mean unavailable. `candidate` is the single frozen fit.
- [Paired results](evidence/results.csv), [height bands](evidence/height_bands.csv), [coverage](evidence/coverage.json) and the [public diagnostic](evidence/public43.csv) include adverse cases, alternatives and exclusions. The 24-site [development pilot](pilot.csv) is separate from every held-out total.
- [Access records](evidence/access.json) and [training audit](evidence/FIT_ACCESS.json) document the disjoint block sets. [Governance](GOVERNANCE.md) explains which digests refer to the original run and which apply to the portable packaging.

The numerical evidence and figure derive from Giorgio Angelotti et al., Vesuvius Challenge (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [source notes](SOURCES.md) identify the original acquisitions, published methods, changes, licenses and Codex AI contributions.
