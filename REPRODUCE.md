# Reproduce Remount 1447

Use the project checkout with Python 3.12. The tested system used 64-bit CPython 3.12.16 on Windows. Other platforms can change floating-point arithmetic, companion inference, fonts and compression. The GPU reader is separate from the CPU registration. See [data sources and terms](DATA.md) before retrieving any inputs.

## Additional comparisons

Each study explains its own inputs. Start with the offline checks below. Use separate output directories for each study.

| Task | Instructions |
|---|---|
| Compare the standard direct refit and the released map | [Fitting, read overlap, uncertainty and surface scores](refit/REPLAY.md) |
| View identical XY cuts through the competing maps | [Rebuild the four overlays](refit/sections/README.md) after preparing both direct fits |
| Compare original-frame transfers with scrollread | [Fit the source map](scrollread-fit/README.md) and then [run the seven-way comparison](scancheck/REPLAY.md#compare-a-fresh-fit-to-the-original-study) |
| Fit a native scroll-relink transform from the public landmarks | [Offline calibration and same-points comparison](fairfit/REPLAY.md) |
| Apply HARMOS before Remount | [Optional point, grid and crop workflow](hybrid/README.md) |
| Check what carried over to a second scroll | [Independent PHerc. 841 study](pherc841/README.md). Run `cd pherc841` first and use a separate environment. |

Run `python refit/compare_routes.py` from this directory to redraw the direct comparison from the included summary tables. To verify the packaged reports without retrieving scans, run `python refit/verify_refit.py` and `python fairfit/audit_fairfit.py`. These checks test the reported values for internal consistency. See each replay for instructions to recompute the measurements.

## Install and check without CT

In a new virtual environment, run these commands from the checkout root. Keep the checkout as the current directory for all commands below unless otherwise indicated.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest -q
python verify_release.py
python confidence/verify.py
```

An optional test of 21 original public mesh directories skips unless `SCROLLPHASE_MESH_SAMPLES` points to a complete local mirror including extra malformed and out-of-scope surfaces. That mirror is unnecessary for reproducing any of the six transfers. The [reader companion](reader/README.md) has a separate environment and tests.

The repository includes both sets of reference measurements and all four comparison tables. The following recreates the figures and independently verifies summaries and intervals without downloading CT. Use a fresh path for each output.

```sh
python presentation/make_figures.py --input results --out ../charts
python presentation/verify.py --input results --out ../charts
```

## Refit the supplied coefficients offline

Use one BLAS thread to avoid oversubscription. In PowerShell use `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"`. In a POSIX shell use `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The full dense solve and lattice sampling take considerably longer than point queries. A quick, coarser fit is available with `--quick` but will not match the release.

```sh
python -m scrollphase.fit calibration/train.jsonl --dense calibration/dense.jsonl --out ../rebuilt.npz
python verify_release.py --model ../rebuilt.npz
```

The fitted file contains the two affine matrices, displacement grids, step sizes and helical coefficients. The reference SHA-256 is `a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1`. Check native coordinate differences as well as binary identity. Numerical libraries can produce different bytes.

## Recreate the TIFXYZ outputs

The six source grids need 24 small metadata and coordinate files, not entire volumes. The following command requires anonymous HTTPS access to the public S3 bucket. Choose a new mirror or omit `--fetch` and point to the existing mirror.

```sh
python reproduce_meshes.py --urls
python reproduce_meshes.py --sources ../source-grids --fetch --out ../remount-grids
```

Check against [mesh coverage](COVERAGE.md), [manifest](transferred/manifest.json) and [file digests](transferred/SHA256SUMS). The separate native geometry check used an external C++ kernel. The portable rerun verifies stored vertices, metadata and derivatives in Python. Keeping a common raster is an optional second workflow, outside the native-grid reproduction.

## Replay fixed map comparisons

The installed point and mesh commands never fetch external code. The following optional command explicitly downloads nine pinned reference files, including Python implementations of HARMOS and Carryover, into the cache. Inspect the [reference list and checksums](scrollphase/compare.py) and the downloaded sources before running comparison or surface commands. Scoring runs these verified third-party modules in the current environment. Use an isolated, trusted cache.

```sh
python -m scrollphase.compare --cache data --fetch-references
python -m scrollphase.compare --cache data --split eval --reference results/eval.jsonl --out ../replay
python -m scrollphase.compare --cache data --split reserve --reference results/reserve.jsonl --out ../replay
python ablation.py --cache data --out ../replay/ablation.csv
```

These stages need no scan blocks. Compare the two new `*_errors.csv` files and the ablation file with [results](results). Use row-level numerical comparisons if versions differ.

## Rebuild local references and raw grid correlations

Use the frozen site list. The two download steps request 1,584 level-zero 64³ blocks across three frames, plus shard indexes and metadata. They use HTTP range reads and reuse the cache. The FFT step reads only local inputs. It records missing or failed sites. If a download fails, repair the cache before interpreting the reference results. Each reconstruction of a reference file requires a new output path.

```sh
python -m scrollphase.cohort eval --cache data --workers 3
python -m scrollphase.cohort reserve --cache data --workers 3
python independent/independent_fft.py --split eval --cache data --out ../replay/eval.jsonl --workers 2
python independent/independent_fft.py --split reserve --cache data --out ../replay/reserve.jsonl --workers 2
python -m scrollphase.compare --cache data --split eval --reference ../replay/eval.jsonl --grid --out ../replay
python -m scrollphase.compare --cache data --split reserve --reference ../replay/reserve.jsonl --grid --out ../replay
python sections/make_sections.py --sites sites.json --scores results --cache data --out ../sections
python sections/check_sections.py --sites sites.json --scores results --cache data --out ../sections
```

The two comparison commands refresh the score files in the chosen output directory. Never point that output at the release tables. [Reference gates and controls](independent/protocol.md) · [Illustrated sections](sections/README.md) · [Normal-profile test](surface/README.md)

## Remeasure calibration from public volumes

Skip this stage if using the supplied training logs. A complete replay requests several thousand blocks. Allow several GB for cached data. Use a fresh work directory for the output logs and one process per log. The second command reads the frozen initial plan. The third reads `extra.json` and downloads the extra B and C blocks as needed.

```sh
python -m scrollphase.cohort train --cache data --workers 3
python -m scrollphase.match train --cache data --workers 2 --out ../replay/train.jsonl
python -m scrollphase.dense --cache data --workers 2 --out ../replay/dense.jsonl
python -m scrollphase.fit ../replay/train.jsonl --dense ../replay/dense.jsonl --out ../recomputed.npz
python verify_release.py --model ../recomputed.npz
```

Expect 953 accepted original-to-sharper pairs, 778 initial sharper-to-remount pairs and 3,651 extra sharper-to-remount pairs. The fitting step checks the frozen plans, block identities and accepted positions. Never use the test references to fit a replacement.

## Follow-up experiments

- The [inspection screen](confidence/README.md) runs offline, including its separate development-based ranking checks.
- The [surface panel](surface/README.md) has its own frozen vertex list and steps. The [independent replay](surface_qa/README.md) includes optional native CPU checks.
- The [external 48-point comparison](held-out-48/README.md) reproduces the upstream numbers before testing these coordinates. It needs only small reference files.
- The [fixed-position image study](texture-study/README.md) checks texture over 1,536 other surface neighborhoods. Use a separate cache with at least 7 GB free.
- The [optional fixed-reader comparison](reader/README.md) uses different dependencies and a private working directory outside this checkout. Keep source images, labels, CT blocks, predictions and model files out of version control.
