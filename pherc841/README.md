# PHerc. 841 · Register survey and zoom coordinates

Map points between two CT acquisitions of PHerc. 841 or compare how the official and fitted maps transfer your existing categorical labels. The five supplied JSON files contain a fixed, smooth correction to the full official R2 registration. A point query requires the public R2 record, NumPy and SciPy. It does not require CT, a GPU or a new fit.

**Choose by use case.** The fit placed points closer to automated CT correspondences on two held-out panels. **The surface texture test went the other way.** Use the [paired label workflow](PAIR_USAGE.md) to check specific transfers before changing an existing annotation pipeline. Keep the official map as a comparison.

| Check | Frozen PHerc. 841 fit | Official R2 | Public atlas |
|---|---:|---:|---:|
| Evaluation, median / P90 F0 voxels, 95 of 144 accepted | 1.577 / 4.389 | 2.017 / 6.343 | 1.742 / 6.115 |
| Reserve, median / P90 F0 voxels, 67 of 96 accepted | 1.766 / 3.751 | 2.049 / 4.284 | 2.109 / 4.055 |
| Surface texture, mean bandpass correlation, 93 sites | 0.64868 | 0.66084 | 0.65658 |

Smaller point discrepancies and higher texture correlations are preferable. One F0 voxel is 2.403 µm. The zoom data used for matching had 9.612 µm sampling. These automatic references cannot establish correct sheet identity. The fit lost to R2 at 26 evaluation and 21 reserve matches. Its worst evaluation error was larger than the atlas's. See [paired results and adverse cases](RESULTS.md), the [independent point study](assessment/README.md) and [surface evidence](surfaces/evidence/summary.csv).

## Start in the PHerc. 841 directory

From the repository root, run `cd pherc841`. If you extracted this study separately, start beside `model841.py`. Use this folder’s `requirements.txt` and test commands. The parent package installer and its default test suite cover PHerc. 1447 only.

Generated outputs in the examples go to `../../pherc841-work/`, beside the repository. For a different layout, substitute a private writable directory outside the checkout. The default download cache is ignored by Git. Keep it out of archives and use `PHERC841_CACHE` for an external cache. This variable affects the reader’s cache lookup. Explicit command-line paths still select the files shown.

## First query

Read the [data terms and credits](SOURCES.md). Use Python 3.12 in a fresh environment and run from this directory. These commands fetch one verified 164,709-byte public transform record and run a generated example. Choose an unused destination for the record.

```sh
python -m pip install numpy==2.5.5 scipy==1.18.1
python get_prior.py --out cache/pherc841/records/map_transform.json
python demo.py --fast
```

Already have the original transform? Add `--source path/to/transform.json` to the second command to copy it offline. Skip that command if the verified record already exists. For a private cache elsewhere set `PHERC841_CACHE` to its absolute path, with the file at `records/map_transform.json`. The default is `cache/pherc841` under the working directory. An adjacent `prior.json` takes priority. Use an explicit prior path for an unambiguous override. The model loader never downloads files. For offline use, pass a local file to `get_prior.py --source`, omit download flags on the other tools and set `PHERC841_OFFLINE=1` before the native workflows. The prior downloader and the optional record and mesh fetchers have their own download controls.

```python
from pathlib import Path
import numpy as np
from model841 import load_model

m = load_model(Path("model.json"))
survey = np.array([[3500., 3500., 14500.]])  # illustrative XYZ centers
fine = m.forward(survey)
back = m.inverse(fine)
print(fine, back, m.support(survey))
```

| Frame | Meaning |
|---|---|
| D0 | Survey volume `20250821151531`, native 9.366 µm voxels |
| F0 | Zoom volume `20260319124803`, native 2.403 µm voxels |
| F2 | Zoom level 2, `(F0 + 0.5) / 4 - 0.5` |

The API expects finite **N × 3 XYZ voxel centers** and returns float64. Array indices and patch CLI options use **ZYX**. Support measures the local weight of the fitted residual. Zero reverts to full R2. No support value guarantees tissue, in-bounds image access or registration accuracy. The fit was assessed in a limited overlap of these two acquisitions. The [weights and conventions](WEIGHTS.md) explain the region, taper, inverse and numerical checks.

## Use your own data

- [Map a CSV](POINTS.md) with an ID, XYZ, explicit frames, fractional output and separate bounds flags.
- [Compare two transfers](PAIR_USAGE.md) of the same D0 integer labels onto an F0 or F2 patch. The output preserves separate validity masks, including known class zero. Use a private NumPy or Zarr crop with its true D0 origin.
- [Check the accelerated label sampler](LABELS.md). On six generated 64³ patches, it matched all 1,572,864 class and validity decisions from the full inverse. This checks lookup fidelity. It does not validate real annotations, predictions or ink.

## Reproduce the study

```sh
python -m pip install -r requirements.txt
python -B -m pytest -q
python verify841.py
python assessment/validate841.py
```

The PHerc. 841 tests in this directory need no scans. The paired examples using the official transform skip when it is unavailable. The assessment's numerical audit uses the supplied aggregates and reference records. For a full replay use the [assessment instructions](assessment/README.md). [Training and development](training/README.md) cover the optional native block workflow, all attempted matches, matched alternatives, regeneration and exact-weight checks. Read the [development tradeoffs](DEVELOPMENT.md) before interpreting model selection. The fitted correction was frozen before the separate assessment. No method was selected using the assessment outcomes.

This is a fresh fit on PHerc. 841 following earlier work on PHerc. 1447. The parameters are specific to this survey and zoom. Codex AI agents implemented, tested and documented the work. No external human validation, adoption, endorsement or text recovery is claimed. The [MIT license](LICENSE) covers original code and documentation. [Noncommercial data terms](SOURCES.md) apply separately to the fitted arrays, measurements and source data.
