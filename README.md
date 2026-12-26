# Remount 1447

**Take a point or an entire papyrus surface from either 116 keV reconstruction of PHerc. 1447 and find it in the separately mounted 99 keV scan.** The checkout includes [six transferred tifxyz grids](transferred/meshes), the fitted CPU transform, a command for comparing small CT crops and the matched positions used to calibrate it. Point and mesh transfer work offline.

The two December volumes have different orientations and voxel sizes. A global rotation and scale cannot account for all the local displacement. Remount 1447 fits **4,429 direct local correspondences** between the sharper reconstruction and the remount. Researchers with meshes on the original reconstruction can use an extra stage to keep their existing coordinates.

**76% fewer discrepancies over one voxel.** In a retrospective comparison, we kept scroll-relink's fitting algorithm unchanged and replaced its 216 landmark pairs with Remount's 4,429. Across 494 accepted evaluation and reserve locations, the number of points more than one destination voxel from the automated CT reference fell [from 55 to 13](fairfit/evidence/performance.csv).

[Try a crop](USAGE.md) · [Use a mesh](COVERAGE.md) · [Full benchmark](presentation/EVIDENCE.md) · [Methods](METHODS.md) · [Reproduce](REPRODUCE.md) · [Data and rights](DATA.md)

**Already using scroll-relink?** Choose between two workflows. The [Python adapter](interop/README.md) uses the supplied Remount field with `segments.carry` in either direction. The [native fitting example](fairfit/README.md) uses the 4,429 correspondences to make a new two-way `transform.json` with scroll-relink's own fitter. Neither operation needs a CT download. They apply different interpolations to the same calibration.

**Starting from an original 116 keV tracing?** The [optional HARMOS route](hybrid/README.md) moves points, surfaces and CT crops through the sharper reconstruction before applying the direct calibration. Use level-zero voxel centers and check the source volume ID. The two 116 keV grids have the same pitch and different coordinates. Keep original point addresses. The [hybrid reverse check](hybrid/REVERSE.md) can refuse a whole batch near the detector axis, where distinct positions can have the same destination.

![A low-contrast example, a large reduction in registration discrepancy and a case that favors the prior approach, on matched XY sections of PHerc. 1447.](sections/ct_sections.png)

Each row compares the same section of the sharper reconstruction with the remount sampled using two maps. In the overlays, red is the remount and cyan is the source. Look along the dark band in the middle row. The last row illustrates the danger of judging a 3D match by one plane. [Section selection, other planes and a magnified profile](sections/README.md). Adapted from Vesuvius Challenge, ESRF and Biblioteca Nazionale di Napoli, [CC BY-NC 4.0](DATA.md).

## Select the right input frame

| Name | Volume ID | Pitch | Model key |
|---|---|---:|---|
| B · sharper VCTomo | `20261223155235` | 8.640 µm | `PHerc1447-sharp` |
| A · original | `20250521151220` | 8.640 µm | `PHerc1447` |
| C · 99 keV remount | `20261223111419` | 8.139 µm | Destination of either model |

Use **level-zero voxel centers in XYZ**. NumPy and TIFF stacks have ZYX axes. A and B come from the same exposure and still have different coordinates. Keep each volume ID with the data. For inverse point transfer, choose the key for the desired 116 keV frame and supply C's ID as the source.

## What does direct calibration add?

We fitted [scroll-relink](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) directly from the sharper reconstruction to the remount with its standard remount settings. The fresh fit used 216 landmarks. The released Remount field uses 4,429. Against the same automated CT matches, Remount was closer at 276 of 319 evaluation locations and 149 of 175 reserve locations. It was farther away at the remaining 43 and 26. These are two calibrations of the same specimen.

![Median and 90th percentile distances to automated CT matches in destination voxels. Direct refit medians were 0.427 and 0.401 against 0.203 and 0.212 with Remount.](refit/compare_routes.png)

**How much comes from the landmarks?** Giving scroll-relink the same 4,429 correspondences lowered its medians to 0.248 and 0.258. Remount's equally weighted fit gave 0.203 and 0.209. The upstream fitter had the better evaluation 90th percentile, 0.615 versus 0.645. A local spline on the same landmarks also performed well. The reusable calibration accounts for much of the gain. [Same-points test](fairfit/README.md) · [Direct refit](refit/README.md) · [Paired uncertainty](refit/HEIGHT_STATS.md)

**Does the difference appear on real surfaces?** Applying HARMOS first in both workflows, average texture correlation increased from 0.7017 with the direct refit to 0.7149 with Remount. Of 1,536 locations, 1,042 improved and 494 worsened. These image comparisons cannot certify a physical sheet match or show that more ink is readable. [Six-grid comparison](refit/TEXTURE.md) · [Source data and figure attribution](refit/PROVENANCE.md)

The [four fixed CT sections](refit/sections/README.md) show both direct workflows and the native dense fit at identical positions. The dark band at site 915 aligns more closely with either dense map. At 631 the 216-point fit has the highest section correlation, and at 991 the native dense fit beats the released field on both section correlation and 3D distance.

### Starting in A instead of B

We also compared the original A → C route with [scrollread's default second-scan fit](scancheck/README.md). The median discrepancy fell from 0.885 to 0.361 C voxels on evaluation and from 0.850 to 0.344 on reserve. Remount was closer at 292 of 332 and 163 of 186 accepted matches. All 528 raw CT grids retained their common support. In the seven-way comparison, the **strongest median alternative without Remount** was HARMOS followed by the direct scroll-relink refit, at 0.543 and 0.508.

These additional checks reuse the original sites. Excluding every local fitting window at coarser resolutions left only four accepted evaluation sites and seven reserve sites. Results describe these workflows on this specimen. They cannot establish accuracy on entirely unseen tissue. [Calibration overlap](scancheck/EXPOSURE.md) · [Rebuild and compare](scancheck/REPLAY.md)

## Try one point

Use a clean Python 3.12 environment. Run from this checkout. The internal name `scrollphase` labels our fitted method in code and results. This is separate from the [similarly named label reconnection tool](https://github.com/ScrollPrize/villa/pull/3136). Keep them in different environments.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest -q
```

```python
import numpy as np
from scrollphase.model import load_model

transfer = load_model("PHerc1447-sharp")
source = np.array([[2917., 3173., 10735.]])
target = transfer.old_to_new(source)
print(target.round(3))  # [[ 5862.08   5797.24  10319.463]]
assert np.allclose(transfer.new_to_old(target), source, rtol=0, atol=1e-4)
```

This is the center of a development crop. To see the two acquisitions together, run

```sh
python -m scrollphase.crop ../pair-1447 --source-id 20261223155235 --origin 2905 3161 10723 --shape 24 24 24 --cache data
```

Open `source.tif` and `remount.tif` on the same grid and use `paired_valid.tif` to exclude unmeasured samples. The command reads only the required blocks from the public volume store. [Crop outputs, support checks and limits](USAGE.md).

## Use your own coordinates

Use a CSV with `x,y,z` and optional `id,volume_id` columns. The following commands use original A coordinates. Choose new output paths.

```sh
python -m scrollphase.transfer points PHerc1447 points.csv ../points-on-C.csv --source-id 20250521151220
python -m scrollphase.transfer points PHerc1447 ../points-on-C.csv ../points-back.csv --source-id 20261223111419
python -m scrollphase.transfer mesh PHerc1447 source.tifxyz ../on-C.tifxyz --source-id 20250521151220
```

For B inputs use `PHerc1447-sharp` and `--source-id 20261223155235`. A mesh directory needs `x.tif`, `y.tif`, `z.tif` and `meta.json`. The default adjusts raster scale for the destination pitch. Use `--common-raster` to keep the input raster for comparison with existing pixel labels. It preserves the vertex grid and missing positions either way. Never combine two raster scales without mapping them explicitly. The [six supplied examples](transferred/manifest.json) preserve 291,464 vertices and 117,360 holes. The 34 previously flagged cells remain flagged. [Mesh exclusions and checks](COVERAGE.md).

**Check the local CT before using a transfer.** The command line checks array bounds. The lower-level Python methods assume the caller masks invalid positions. Neither can establish tissue support, registration accuracy or sheet identity. Treat the extremities and regions outside the [calibration box](USAGE.md) as extrapolations.

The optional [inspection screen](confidence/README.md) flags sparse or inconsistent neighborhoods for closer review. It flagged 22,522 vertices for review and 89 outside its tested range in the supplied grids. It missed the only B reserve case with more than a voxel of discrepancy. A low priority does not certify a point.

The checked reverse point API treats the scan volume as a closed array of voxel centers. Source coordinates must be in bounds. For a disputed inverse estimate within 0.0001 voxel of a face, a projected point must reproduce the input to within 10⁻⁸ C voxel or the transfer refuses the batch. This numerical check does not establish local image support. The [array-face regression cases](tests/test_inverse_faces.py) are outside the region used for calibration.

## How well do the surfaces line up?

We sampled across the papyrus at **527 vertices on the six source grids**, in blocks separate from calibration. At 513 vertices the CT profiles yielded a usable local match. Of these, the number more than half a voxel away along the local normal fell from **132 to 60**. Twenty previously nearby vertices moved outside the threshold. Using [HARMOS](https://github.com/AndreasHad04/vctomo-align) for A → B and our direct B → C map left 56 outside. This is a one-axis signal test. It cannot detect every kind of placement error.

![Normal discrepancies for all six grids, with a median example and a reversal.](surface/normal.png)

[Full vertex experiment](surface/README.md) · [Independent geometry and native sampling checks](surface_qa/README.md) · [Sources and license](DATA.md)

A [second surface test](texture-study/README.md) compared CT texture in fixed 3D neighborhoods at 1,536 other vertices. There was no search for a better local shift. The average bandpass correlation over six grids was 0.6465 with the prior-map mean, 0.7110 with our two stages and 0.7149 with HARMOS followed by our direct B → C stage. The hybrid scored highest on every grid. Both stronger routes use the new calibration. [Side-by-side sections at six fixed points](texture-study/sections.png).

## Original comparison through existing maps

We measured distance to a separately implemented local FFT match, in 8.139 µm destination voxels. Smaller is better. The comparison averages the full [ckchmod](https://github.com/ckchmod/pherc1447-rescan) and [scroll-relink](https://github.com/milosontheGIT/scroll-relink) remount estimates, after the scroll-relink B → A affine for sharper inputs. This was the strongest fixed route through prior public maps by median discrepancy. It is an additional control beyond the six preselected B routes.

| Input and split | Usable / planned | Baseline median | Our median | Our P90 | Lower discrepancy |
|---|---:|---:|---:|---:|---:|
| B · evaluation | 319 / 336 | 0.495 | **0.203** | 0.647 | 287 / 319 |
| B · reserve | 175 / 192 | 0.512 | **0.212** | 0.483 | 159 / 175 |
| A · evaluation | 332 / 336 | 0.768 | **0.361** | 0.795 | 283 / 332 |
| A · reserve | 186 / 192 | 0.853 | **0.344** | 0.732 | 168 / 186 |

Among accepted B matches, **42 → 9** evaluation points and **22 → 1** reserve points differed from the local reference by over a voxel. The median paired change favored the fitted map in all 24 height bands. Local failures matter. At 32 B evaluation points the baseline was closer. A separate check using raw CT intensities on shared grids favored the new map at 281 of 334 B evaluation sites and 167 of 190 reserve sites. [All comparisons, excluded sites and uncertainty](presentation/EVIDENCE.md).

![Discrepancy distributions and raw CT correlations for both sources and test sets.](presentation/registration.png)

**External check.** At [48 automated matches published by ckchmod](held-out-48/README.md), the supplied A → C route was closer than that project's spline at 46 sites and closer than the mean of the two public maps at 42. Three target windows intersect our calibration blocks. The stricter, buffered subset of 15 retained a lower median discrepancy against both prior maps. These panels share a specimen and some spatial support. Their denominators should not be added.

**The calibration matters.** A 40-neighbor spline on the same new pairs essentially tied the continuous field. Existing HARMOS followed by our direct map did slightly better on median original-frame discrepancy. The value here is reusable direct calibration, fast offline transfer and its evaluation. [Additional controls](METHODS.md#additional-controls).

**Better local CT alignment did not establish better ink detection.** On four annotated regions a fixed Reader v3 gave mean AUROC 0.82214 with scroll-relink and 0.82443 with our route to the remount. The paired interval for the change included zero. The sharper reconstruction via HARMOS scored 0.84598. [Six routes, matched settings and negative results](reader/RESULTS.md). No claim of recovered writing, human validation, organizer endorsement or adoption is made.

## A second scroll exposed a limitation

We fitted a **separate** survey-to-zoom map on PHerc. 841. It reduced the median distance to accepted automated matches against official R2 on both sets. On three actual surface grids, the fine-texture measure fell from 0.66084 to 0.64868 over 93 common sites. The surface improvement criterion failed. An improvement in point alignment alone is insufficient reason to switch a surface workflow.

The [PHerc. 841 study](pherc841/README.md) includes a way to compare both transfers of existing categorical labels with separate validity masks. It has [its own data terms](pherc841/SOURCES.md) and environment. To run it, change directory with `cd pherc841` and follow its instructions. The parent installation and tests cover PHerc. 1447.

[MIT](LICENSE) covers original software. [Data-derived artifacts and images](DATA.md) are for noncommercial use under their source terms. Codex AI agents wrote and tested the software and prepared this report. No human technical review has been performed.
