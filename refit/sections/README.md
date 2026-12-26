# PHerc. 1447 · Three maps on the same four CT sections

Start at **915**. Along the diagonal dark band, the red and cyan fringes in the direct refit fade in both 4,429-pair overlays. At **991**, Dense Bend beats the released field on both measures. At **631**, the direct refit has the highest section correlation, only 0.121.

![Four fixed XY sections. Source B in gray, then overlays for the direct scroll-relink refit, released Remount and dense scroll-relink Bend.](direct_sections.png)

These are all four [original examples](../../sections/SELECTION.md), including two large improvements against an earlier baseline. Remount is closer to the 3D match than the refit in all four rows. The refit wins **43 of [319 accepted evaluation sites](../README.md)** overall. These selected illustrations cannot rank methods, establish sheet identity or demonstrate ink recovery.

**Read the overlays.** Red carries C (99 keV). Green and blue carry B (116 keV VCTomo). Noise, contrast and interpolation also produce color. **r** is Pearson correlation on 625 XY samples before display rounding. **d** is distance to a separate automated 3D FFT match in C voxels (8.139 µm each). At 631, the 729-point grid correlation also favors the refit, 0.124 versus 0.120.

**Compare the fits.** The [direct refit](../DIRECT_FIT.md) used its own 216 correspondences. [Dense Bend](../../fairfit/README.md) runs the same scroll-relink fitter on the released field’s 4,429 pairs. Both files store C → B. The replay uses their full inverse branches for B → C.

## Offline replay

Use the [project environment](../../requirements.txt), [eight cached blocks and three reference JSONs](../../sections/README.md#offline-reproduction), [direct snapshot](../REPLAY.md) and [Dense Bend export](../../fairfit/REPLAY.md). Keep these private fits separate. Their native folder names coincide. Run from the repository root with a fresh output path.

```sh
python -B refit/sections/make_direct.py --cache ../local/data --refit ../local/direct/frozen.json --dense ../local/fairfit/PHerc1447-20261223111419-to-20261223155235/transform.json --out ../local/direct_sections.png
```

The script verifies frozen inputs and reports all three measures. It preserves 25 × 25 XY sections at 8.640 µm, trilinear C sampling, a common 0–255 range and 11× nearest-neighbor enlargement. All 2,500 B samples and 60,000 contributing C corners had nonzero support. A digest checks 10,000 displayed sample centers independently of fonts. The script downloads nothing and fits nothing.

CT cropped, resampled, overlaid and annotated from Giorgio Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](../../DATA.md#pherc-1447) (2026), Biblioteca Nazionale di Napoli and ESRF. Figure and measurements under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Code and credits](../NOTICE.md). Codex AI agents created and checked this illustration.
