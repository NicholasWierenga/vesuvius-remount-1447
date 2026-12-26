# Landmark reuse and comparison replay

## Create an upstream map

The inputs are the two public [training logs](../calibration/), validated against the frozen site plans. The fit reads no CT. It uses only accepted positions in the sharper B (20261223155235, 8.640 µm) and remounted C (20261223111419, 8.139 µm) frames. **Original A points require an A → B step first.** This experiment concerns only B → C.

Use Python 3.12, the [project requirements](../requirements.txt) and Git. The checked run used NumPy 2.5.5 and SciPy 1.18.1. Obtain [scroll-relink](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) in a separate directory, inspect the checkout and leave it unchanged. From the Remount root, the commands below assume its location is `../scroll-relink`. A clean checkout must report revision `8f84ca91150cd7cf9eed69a6edddf4a14f742add`. The script verifies Git status and file hashes before imports. It never installs tools or fetches data. Pick a fresh destination outside the repository.

```sh
git -C ../scroll-relink rev-parse HEAD
python -B fairfit/fit_bend.py --source ../scroll-relink --check
python -B fairfit/fit_bend.py --source ../scroll-relink --out ../local/fairfit
```

The unchanged upstream [bend.fit](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/bend.py) chooses stiffness by leave-one-out error on the training data. It uses the [final native radius](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/register.py) of 6.0. This invokes the fitting stage on existing landmarks. The upstream coarse search and image matcher are separate parts of the [direct workflow](../refit/DIRECT_FIT.md). All 4,429 inputs survived. The native solve is dense and took a few minutes with two numerical threads in the checked run. It is more expensive than using the ready-to-query [released field](../USAGE.md).

The output folder contains `PHerc1447-20261223111419-to-20261223155235/transform.json` from the upstream [transform writer](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/transform_file.py) and a report giving scan identity and serialization checks. This is a research transform with its own fit metadata. Its schema version is 1.3.0. No new upstream image diagnostic is implied. Each direction is checked at every retained anchor after reopening through both readers. The script also saves per-fit arrays and receipts for the score replay. Keep generated outputs local. The native file includes the public calibration coordinates.

**Check the map before querying it.** Both the 216-point [direct refit](../refit/DIRECT_FIT.md) and this 4,429-point fit use the same native directory name and C → B direction. Keep the dense run’s `transform.json` and `report.json` together, byte for byte. From the Remount root, the following check reads the local receipt and verifies the ordered landmark pairs against the [dense input digest](evidence/fit_settings.csv). It does not refit the map. The score replay below loads saved fit arrays separately.

**For a grid**, retain a mask of valid triples. Set aside rows with any negative or nonfinite coordinate before passing up to 512 valid points at a time. Write the results back at the same indices and restore the hole markers elsewhere. The upstream helper treats the finite triple `[-1, -1, -1]` as coordinates. A whole-grid call can also allocate a distance matrix with 4,429 columns and up to 100,000 rows, about 3.54 GB at float64 precision.

The file stores XYZ voxel centers. The upstream Python API takes level-zero **ZYX**. To move from B to C use `backward`.

```python
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path("../scroll-relink").resolve()))
from scroll_relink.transform_file import read

folder = Path("../local/fairfit/PHerc1447-20261223111419-to-20261223155235")
path = folder / "transform.json"
raw = path.read_bytes()
receipt = json.loads((folder / "report.json").read_bytes())
record = json.loads(raw)
pairs = np.asarray(np.c_[record["fixed_landmarks"], record["moving_landmarks"]], dtype="<f8")
expected = "51c07d69c52f805e204f994441ec17d2df3fa7c868116ebb963d2c30f0430c08"
if (receipt.get("transform_sha256") != sha256(raw).hexdigest()
        or pairs.shape != (4429, 6)
        or sha256(pairs.tobytes()).hexdigest() != expected):
    raise ValueError("Expected the checked dense landmark fit and its matching report")
bend = read(path)
b_zyx = np.array([[10018.0, 3627.0, 6236.0], [13410.0, 3878.0, 1705.0]])
c_zyx = bend.backward(b_zyx)  # fixed B to moving C
print(c_zyx)
print(bend.forward(c_zyx))  # moving C to fixed B
```

The example's first result was approximately `[9566.2262, 5355.8501, 2331.3811]` in C ZYX. The upstream `segments.carry` accepted the same object and returned the same two B → C predictions. The two directions are separately fitted splines. A round trip need not be exact. Query finite N × 3 points in small batches of at most 512 to bound pairwise-distance memory. Preserve absent points separately and check support in both scans. A coordinate outside the tissue still has an extrapolated numerical prediction.

## Test the recorded comparison

The first command below is standard-library only. The second checks the public training inputs, scoring direction, rejection of altered inputs, numerical ties and interval calculations. The third reproduces the figure. None requires an external checkout.

```sh
python fairfit/audit_fairfit.py
python -m pytest -q fairfit/test_fairfit.py
python fairfit/plot.py --out ../landmarks-check.png
```

After running the fit above, use the same source checkout to reproduce the 25 calibration groups based on public data alone. The five CSV tables are compared against the applicable rows in [evidence](evidence/). The final command checks the two fitting routines against separate SciPy interpolators of the raw target coordinates. It repeats the masks and interval calculations using a different implementation.

```sh
python -B fairfit/score_fairfit.py --source ../scroll-relink --fits ../local/fairfit --out ../local/fair-scores
python fairfit/audit_fairfit.py --scores ../local/fair-scores
python -B fairfit/check_fairfit.py --source ../scroll-relink --fits ../local/fairfit --scores ../local/fair-scores
```

**Optional direct-216 comparison.** Supplying both `frozen.json` and `footprints.json` from the verified [direct fit](../refit/DIRECT_FIT.md) enables the direct landmarks, original fit reproduction and exposure checks. Use fresh working directories. Obtaining those two files from scratch requires the separate upstream registration. Nothing in the commands below reads scan data.

```sh
python -B fairfit/fit_bend.py --source ../scroll-relink --direct ../local/direct --out ../local/fair-full
python -B fairfit/score_fairfit.py --source ../scroll-relink --direct ../local/direct --fits ../local/fair-full --out ../local/fair-full-scores
python fairfit/audit_fairfit.py --scores ../local/fair-full-scores
python -B fairfit/check_fairfit.py --source ../scroll-relink --direct ../local/direct --fits ../local/fair-full --scores ../local/fair-full-scores
```

The full run checks the direct-fit landmark hash, original direct spline predictions and nominal read windows. The archived 216-point transformation reproduced to within 10⁻⁷ voxel at the original anchors and test queries. The [independent check](evidence/verification.json) compared 51,870 numerical values and 48 intervals. The largest discrepancy from the separate interpolation calculations was under 3 × 10⁻¹⁰ voxel. Cross-platform replay allows absolute differences up to 10⁻⁷ in numeric table fields. New source data, changed flags, mismatched digests or an unexpected site count fail the comparison.

## Read the evidence

- [Fit settings](evidence/fit_settings.csv) give the retained count, automatically selected stiffness and digest of the ordered B and C XYZ pairs. Coordinates are encoded as little-endian float64, one B triple followed by one C triple per row.
- [Performance](evidence/performance.csv) includes the common affine control, equal-weight continuous Remount fit (`uniform`), native upstream fitter (`bend`), actual correlation-weighted continuous field (`weighted`) and released lattice. The weighted medians were 0.20253 and 0.21210, versus 0.20261 and 0.21208 on the lattice. [Geometry](evidence/geometry.csv) separates the field discretization discrepancy in C from native distance to the closest training site in B.
- [Paired differences](evidence/paired.csv) are baseline minus comparison. Wins favor the comparison. For `change_bend` and `change_uniform` the fitter is held fixed while switching from the 216 direct sites to the 4,429 Remount sites. The paired gains for Bend were 0.15764 and 0.15173 voxels. The corresponding gains for the equal-weight Remount smoother were 0.16897 and 0.16754. The data sources differ in measurement and sampling. Do not decompose these medians additively.
- The [attempt counts](evidence/accounting.json) retain the original 17 and 17 failed FFT matches. The native exposure check leaves 314 and 174 accepted sites. Removing nominal scale 1, 2 and 8 direct-workflow read boxes leaves 240 and 139. The dense equal-weight smoother still gained 0.03551 and 0.03718 on those groups. The direct-216 intervals then included zero on both. Whole-object previews preclude total separation.
- Each of the [24 balanced draws](evidence/draw_summary.csv) uses nine training points per band. These rows describe subsampling sensitivity. The separate uncertainty calculation resamples 24 whole **test** bands 10,000 times with seed 1447. It uses the median across sites from the repeated bands. Intervals are descriptive and unadjusted for multiple comparisons. See [the retrospective plan](PLAN.md).

## Credits and use

The original scripts and documentation are covered by the [Remount MIT license](../LICENSE). The upstream [scroll-relink authors](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) license their software under [MIT](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/LICENSE) and distinguish their [scan-derived data terms](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/README.md#licences). No upstream source, competitor landmarks, fitted parameters or CT images are bundled here.

Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri* (2026), [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447). See [full authors, scans and notices](../DATA.md), including the Biblioteca Nazionale di Napoli, ESRF and the Vesuvius Challenge teams. The aggregate evidence and locally generated transformations derive from these data by resampling existing landmarks, fitting new fields and computing paired numerical comparisons. Retain attribution and describe changes for noncommercial reuse under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Codex AI agents implemented and tested this analysis. Automated checks do not establish physical sheet identity or independent human validation.
