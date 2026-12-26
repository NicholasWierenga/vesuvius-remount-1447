# PHerc. 841 surface comparison

The candidate had **lower average local texture agreement** than the full nonlinear revision 2 (R2) registration. The candidate also averaged below the atlas, with an interval spanning zero. The five sections below show examples from each grid and both extremes of the observed change. The paired comparison uses all eligible sites.

## Paired result

The [main trial table](../evidence/summary.csv) reports the canonical `main_texture` comparison. All three methods had usable texture measurements at 93 of 97 sites. The site score is signed normalized cross-correlation (NCC) of bandpass-filtered survey and fine-scan patches at zero shift. Higher scores indicate greater local agreement. There was no search for a better shift at plotting time.

| Comparator | Equal-grid NCC | Candidate minus comparator | Simultaneous 95% interval |
|---|---:|---:|---:|
| Full nonlinear R2 | 0.66084 | −0.01216 | [−0.02121, −0.00311] |
| Atlas | 0.65658 | −0.00790 | [−0.01695, +0.00115] |

The candidate's equal-grid NCC was 0.64868. Each grid receives equal weight after averaging its paired sites. The intervals use the trial's 10,000 paired resampling draws over 33 occupied 256³-voxel survey cubes. They describe these data. Proximity to calibration data, shared geometry and neighboring layers limit the conclusions. Local correlation alone cannot establish winding identity or anatomical accuracy. See the [trial design and limitations](../README.md).

![Candidate minus full R2 and atlas, with three surface grids on a common signed axis. Both overall differences are negative.](evidence/change.png)

Each dot averages the paired differences in one occupied cube within one grid. The same cube can appear on more than one grid, so the three dot counts need not sum to 33. Triangles show site-weighted grid means. Diamonds show the equal-grid means. The gray band within ±0.001 NCC is a display convention only.

| Short ID | Published segment | Paired sites | Occupied cubes |
|---|---|---:|---:|
| w00 | `20260220213127-w00` | 34 | 23 |
| 214732 | `20260220214732-auto_grown_20260220144552896` | 33 | 22 |
| 022814 | `20260221022814-auto_grown_20260220174252405` | 26 | 15 |

## Reading the sections

**First sites.** P000, P001 and P002 were the first sites with available blocks on their respective grids, in the frozen row order. They illustrate the three grids and do not estimate a typical effect.

![First site per grid. The candidate changes NCC by −0.0911, −0.0280 and +0.0435 against R2.](evidence/first.png)

**Selected extremes.** Among the same 93 paired sites, P090 had the largest loss (−0.2080) and P075 the largest gain (+0.0638) against full R2. Both are on w00. These examples were selected by the measured change after scoring.

![Normal sections at the lowest and highest site-level changes against R2.](evidence/extremes.png)

Each row samples the same 33 × 41 survey lattice three ways. The left image is the survey. The next two show the fine acquisition through full R2 and through the candidate. The dashed horizontal line marks zero normal distance. The white vertical guide locates the central intensity profiles. Purple marks missing interpolation support. Profiles retain only samples shared by all three views. The counts above each row refer to displayed samples. **ΔNCC comes from a separate 9 × 17 × 17 texture patch** at the same site. The plotted profiles are raw intensities with the same 0–255 display window in every image.

The axes use the local D0 tangent and normal, with 9.366 µm between samples. Fine positions are absolute F0 voxel-center XYZ and are sampled at F2 with 9.612 µm pitch. The conversion is `F2 = (F0 + 0.5) / 4 − 0.5`. Arrays use ZYX order. Each trilinear sample must fit its assigned block. The renderer corrects only floating-point overshoot within eight machine spacings at 255, preserving genuine out-of-range errors. It does not fit or change the registration.

## Reproduction

From `pherc841/`, prepare the mesh cache as described in the [main workflow](../README.md) and run the surface replay with plots enabled. Keep generated intermediate data outside the checkout. Skip the first command if the [surface replay](../README.md) already generated this folder with plots.

```sh
python surfaces/replay_surface.py ../../pherc841-work/surface-run --plots
python -m surfaces.sections.build_figures ../../pherc841-work/surface-run ../../pherc841-work/redrawn-figures
python -m pytest -q surfaces/sections
```

The second command uses the existing `rows.json`, `summary.json` and the `first` and `extremes` folders containing `panel.json` and `samples.csv`. It checks the comparator, site order, sampling coordinates, center conversion and masks, then writes only `first.png`, `extremes.png` and `change.png` to a new directory. It makes no scan or model calls. Rendering can vary with fonts and plotting-library versions.

For in-memory use, import `sections` with `from surfaces import sections`. Then `sections.render_panel(records, target, name="candidate", fn=..., official=..., reference_sha256=...)` consumes ordered sites with preloaded 64³ ZYX blocks, XYZ block indices, a D0 center and orthonormal tangent and normal vectors. Both callables take N × 3 absolute D0 XYZ and return N × 3 absolute F0 XYZ. The caller must verify block assignments and use the full R2 transformation. The panel API saves intermediate sample tables locally. `sections.render_plot(raw, report, new_png)` draws the paired comparison from the complete trial dictionaries.

## Data credit and license

The three figures in `evidence/` are adaptations of [PHerc. 841 data](https://scrollprize.org/data_browser/PHerc0841) made available by the **Vesuvius Challenge**, **Biblioteca Nazionale di Napoli “Vittorio Emanuele III”**, Officina dei Papiri Ercolanesi, and the **European Synchrotron Radiation Facility (ESRF)**, Grenoble. Credit the scanning, reconstruction and segmentation contributors. G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. [Dataset citation and rights](https://github.com/ScrollPrize/open-data#citation).

The survey uses scan `20250719115350`, [volume 20250821151531](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/.zattrs). The fine acquisition uses scan `20250721195912`, [volume 20260319124803](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/.zattrs). Changes include cropping, reorientation, resampling, coordinate and support annotations, intensity profiles and statistical summaries. The figures are provided under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), subject to the [source notice](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt). Preserve attribution and identify modifications. No endorsement is implied. The repository's software license applies separately to original code.

The comparison uses the [official nonlinear R2 mapping](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json) and the [published registration atlas](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d). AI agents developed the plotting code, ran the checks and prepared these descriptions.
