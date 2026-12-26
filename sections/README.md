# PHerc. 1447 · What changes in a CT section?

Start with the [enlarged section and intensity profile](ct_detail.png). At site 915 a dark band crosses the source image diagonally. The averaged baseline produces red and cyan fringes along its edges. The direct map brings the dark band closer to its position in the source. In the center-row profile, look at the dip between offsets −6 and −3. The section correlation rises from **0.662 to 0.908**.

This is a large-change example. Of 319 evaluation sites with an accepted local reference, only 12 had a distance reduction above one remount voxel. The [three-case XY comparison](ct_sections.png) and [orthogonal views](ct_orthogonal.png) show how different other sites can look.

| Selection | Site | B center XYZ | FFT distance, baseline → direct | 3D grid r | XY section r |
|---|---:|---|---:|---:|---:|
| Median change | 631 | 6236, 3627, 10018 | 1.214 → 0.946 | 0.117 → 0.120 | 0.104 → 0.105 |
| Large reduction | 635 | 3559, 4823, 9835 | 1.289 → 0.131 | 0.827 → 0.912 | 0.815 → 0.901 |
| Reversal | 991 | 6369, 2788, 14743 | 0.636 → 0.726 | 0.810 → 0.808 | 0.812 → 0.813 |
| Large reduction, close-up | 915 | 1705, 3878, 13410 | 1.630 → 0.454 | 0.644 → 0.866 | 0.662 → 0.908 |

Distances are in native C voxels. At site 915 the reduction of 1.1755 voxels corresponds to 9.57 µm in C. This is a change in the distance to an automated 3D reference. It cannot establish the physical registration error or prove that two structures belong to the same sheet.

**Site 631** sits at the median paired distance change of the 319 accepted sites. Its central section shows little structure and has unusually low correlation. It illustrates why the median change alone says little about visual usefulness. **Site 991** favors the baseline on both 3D measures, even though the central XY section very slightly favors ScrollPhase. The other planes show the same locations from different directions.

## How the cases were chosen

These are post-evaluation illustrations. The [selection rule](SELECTION.md) was recorded after the evaluation scores were known and before viewing sections for this demonstration. It ranks sites by proximity to the median within all accepted cases, the 12 reductions over one C voxel, and the 32 negative reductions. Site IDs break ties. The full-support requirement excludes site 843 from the reversal group. Sites 635 and 915 are equally central among the large reductions. The lower ID appears in the main comparison and the other in the supplementary close-up. The choice of illustrations did not change a score, model or fit.

## How to read the images

- **B** is the [sharper 116 keV reconstruction](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json), volume 20261223155235. **C** is the [99 keV remount](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json), volume 20261223111419. Coordinates refer to level-zero voxel centers in XYZ. Arrays use ZYX order.
- **Affine + mean** first maps B to the original reconstruction A with the [scroll-relink affine](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/transforms/PHerc1447-20261223155235-to-20250521151220/transform.json). It then takes the coordinate-wise mean of the complete [ckchmod A → C prediction](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/results/20250521151220-to-20261223111419.json) and [scroll-relink inverse prediction](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/transforms/PHerc1447-20261223111419-to-20250521151220/transform.json). This was the strongest runnable comparator by median B → C discrepancy among those evaluated. **ScrollPhase** applies the frozen direct B → C map.
- **Common support.** A section contains 25 × 25 source samples, centered on the fixed benchmark grid. Every sample starts at the same B location for both maps. Each predicted C position is sampled by trilinear interpolation in its designated target block. The displayed B samples and every nonzero-weight C interpolation corner are nonzero and in bounds. No per-method cropping, fitted shifts or section-specific intensity adjustment is used.
- **Scale.** Both predicted sections are displayed on B's 8.640 µm grid. A panel covers 216 µm edge to edge. Each 50 µm bar spans 50 / 8.640 source pixel widths. The 8.139 µm C pitch converts reference distances. The display magnifies individual samples by nearest-neighbor replication.
- **Overlay.** All displays use a linear 0–255 scale. Red is the resampled C value. Green and blue both use B. Gray indicates similar intensity. Noise, exposure, reconstruction differences and interpolation can all introduce color. The profile uses the middle source row and both unrounded interpolated signals.
- **Different measurements.** The FFT discrepancy compares predicted and matched positions at the overlap reference point. The grid correlation uses 9³ positions spaced three B voxels apart. Each section correlation uses its own 625 densely sampled positions, including the grid center. The two correlations use Pearson's r. They need not change in the same direction.

## Offline reproduction

Run with the repository's `scrollphase` package and frozen model importable. The tested environment used Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, Pillow 13.0.0, vc-delta3d 0.3.2 and requests 2.34.2. From the directory containing these scripts, adapt paths to the local checkout.

```sh
python make_sections.py --sites ../sites.json --scores ../results --cache ../data --out rerun
```

The score folder must contain `eval_errors.csv`, `eval_grid.csv` and `eval.jsonl`. The cache must contain the three pinned transforms `ck.json`, `relink.json` and `relsharp.json`, plus the eight level-zero VC-Delta3D blocks listed below. Within the cache their paths are `sharp/0/blocks/Z_Y_X.bin` and `dec/0/blocks/Z_Y_X.bin`. The figures need no full volume. The scripts make no network requests.

| Site | B block XYZ | C block XYZ |
|---:|---|---|
| 631 | 97, 56, 156 | 36, 83, 149 |
| 635 | 55, 75, 153 | 80, 63, 146 |
| 991 | 99, 43, 230 | 34, 97, 227 |
| 915 | 26, 60, 209 | 111, 78, 205 |

The [machine-readable manifest](ct_sections.json) records input and decoded block hashes, site ranks and exclusions, native point coordinates, measured scores, output checks and PNG hashes. The replay checks both original scores at each site and independently recomputes trilinear interpolation from the eight corners. It then reads each saved PNG, checks the RGB value at every displayed sample center and measures the scale bar. PNG bytes may vary with rendering software.

For the optional comparison against the entire benchmark, use a complete, verified comparator cache including its upstream code. This checks the original grid generator, all maps' in-bounds support, both coordinate arrays and all section correlations.

```sh
python check_sections.py --sites ../sites.json --scores ../results --cache ../data --out rerun
```

## Source and changes

Giorgio Angelotti et al., Vesuvius Challenge, *CT Scans of Herculaneum Papyri* (2026). [Dataset citation and credits](https://scrollprize.org/data#how-to-cite) · [PHerc. 1447 catalogue](https://scrollprize.org/data_browser/PHerc1447) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The papyrus is held at the Biblioteca Nazionale di Napoli “Vittorio Emanuele III”, Officina dei Papiri Ercolanesi. The scans were acquired at ESRF, Grenoble.

These noncommercial research figures derive from cropped CT values. Changes comprise coordinate transfer, trilinear resampling of C, display magnification, color-channel overlays, annotations and a center-row profile. The source intensities remain in the original 8-bit scale. No ink predictions, segment renders, transcriptions or generated imagery enter these examples.
