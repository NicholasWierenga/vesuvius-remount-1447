# Native paired CT crops

Use a point on an existing PHerc. 1447 mesh to inspect the same patch in two acquisitions. The command samples the remounted 99 keV scan on the original 116 keV grid. Every output TIFF shares that grid. No whole volume is downloaded.

Run from the repository root with the ScrollPhase model and public volume reader installed. This example is a development site on the sharper reconstruction.

```sh
python -m scrollphase.crop pair-1447 --source-id 20261223155235 --origin 2905 3161 10723 --shape 24 24 24 --cache data
```

The output directory must be new. The cache can be reused. Missing blocks are requested anonymously from the [official open data bucket](https://scrollprize.org/data_browser/PHerc1447). Use the original scan’s ID only with coordinates measured in that frame.

| Source volume ID | Reconstruction | Approximate calibrated Z interval, inclusive |
|---|---|---|
| `20250521151220` | Original 8.640 µm | 1800–22783 |
| `20261223155235` | Sharper 8.640 µm | 1750–22700 |

Both map into `20261223111419`, a separate 8.139 µm acquisition. Origin and shape are integer **X Y Z** triples at level zero. Each side may contain 1–128 samples. Origin is the first voxel centre. For an existing native point, round its coordinates and subtract half the requested shape rounded down. The selected centre is origin plus `shape // 2` on each axis.

## Reading the result

Open each TIFF as a grayscale stack in **Z Y X** order. Pixel spacing in all three output axes is 8.640 µm. At array index `[k,j,i]`, the source position is `origin_xyz + (i,j,k)`.

| Output | Meaning |
|---|---|
| `source.tif` | Native 116 keV uint8 samples. Zero pads unsupported positions. |
| `remount.tif` | Trilinearly sampled 99 keV float32 intensities, zero where unsupported. |
| `source_valid.tif`, `remount_valid.tif` | Per-scan uint8 support masks. One means measured. Every nonzero-weight interpolation corner must be in bounds and nonzero. |
| `paired_valid.tif` | Use pixels with value one for paired measurements. This requires both support masks and positions inside the calibration box. |
| `remount_x.tif`, `remount_y.tif`, `remount_z.tif` | Float64 sampling coordinates in native 99 keV voxels. NaN outside the source volume. Coordinates can exist without a valid intensity. |
| `metadata.json` | Grid origin and dimensions, volume IDs and URLs, pitch, model checksum, acceptance counts, centre and calibration limits. |

The calibration sites were selected on central tissue. A coarse guard limits both X and Y to 256–7999, in addition to the source-specific Z intervals. These bounds cannot guarantee local accuracy. The reader represents missing blocks with zeros. The masks conservatively discard all zero-valued samples, including any genuine zero. A valid mask certifies data support only. Inspect the CT before interpreting sheet identity.

The default refuses crops extending outside the box or whose centre lacks paired data. `--allow-extrapolation` permits inspection there. Such positions stay excluded from `paired_valid`, and `center_accepted` records the decision. A crop with no jointly measured samples always fails.

## Verification

`python -m pytest -q tests/test_crop.py` uses synthetic data offline. On 25 December 2026, the command above also ran with network reads disabled against two cached development blocks, sharp ZYX (167,49,45) and remount ZYX (161,90,91). Reading the TIFFs back yielded 13,824 paired voxels and Pearson correlation 0.926376. This checks extraction and file handling on one development site. It does not estimate performance on unseen regions.

Follow the [dataset licence and citation terms](https://scrollprize.org/data#licenses). Keep unpublished discoveries private under the [challenge rules](https://scrollprize.org/faq).
