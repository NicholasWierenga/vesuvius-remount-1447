# Fixed Reader v3 check for ScrollPhase

This companion measures how coordinate transfer changes ink-label agreement on PHerc1447. It keeps the reader fixed and evaluates all six routes on the **same 6,879,459 reviewed pixels**. See [measured results](RESULTS.md), [aggregate JSON](results.json) and [source and license notices](NOTICE.md). No training, transcription or human assessment of legibility was performed.

## Six routes

The reference surface is Youssef Nader’s saved w058 and w060 TIFXYZ grid on the original scan. A is volume 20250521151220. B is its sharper VCTomo reconstruction 20261223155235. C is the separately mounted 99 keV acquisition 20261223111419.

| Output ID | Samples | Map from original XYZ |
|---|---|---|
| old | A | Identity |
| vctomo | B | scroll-relink inverse affine |
| harmos | B | HARMOS version 2 fine point map, all 48 views |
| new99 | C | scroll-relink inverse affine and full inverse spline |
| phase | C | ScrollPhase `PHerc1447` on A coordinates |
| hybrid | C | HARMOS A→B, then ScrollPhase `PHerc1447-sharp` on those B coordinates |

HARMOS supplies an A→B map only. The hybrid composes two coordinate transforms before sampling C once. The nearest like-for-like 99 keV comparison is phase versus new99. The hybrid check examines sensitivity to the A→B part of the path. It shares the B→C field with phase. Differences between B and C also include acquisition and reconstruction changes.

## Run from a checkout

Use Python 3.12 with a CUDA-capable NVIDIA device. Tested on Windows with a 16 GB RTX 5080 Laptop GPU. Use a clean virtual environment. From the `reader/` directory of the trusted Remount 1447 checkout, point `--scrollphase` at its parent. Keep the private work directory outside the checkout.

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider
python run.py --scrollphase .. --work ../../reader-local
```

The final command is also valid from another working directory using absolute paths to `run.py`, the checkout root and the private workspace. It runs these stages in order.

1. Check the sibling package, calibration and cache recipe. Fetch the [pinned public inputs](inputs.json) via anonymous HTTPS. Each non-CT file is SHA-256 checked. Add `--inputs-only` to stop here.
2. Read only required level-zero CT cubes from public S3, checking byte ranges and shard-index CRC32C. Render all 24 stacks and cache HARMOS coordinates. Add `--render-only` to stop before GPU inference. Use `--workers 3` to limit parallel reads.
3. Load the pinned Reader v3 checkpoint locally with `weights_only=True`, enforce matching network weights and read all panels at batch 4. The inference process uses CUDA FP16 autocast, no compilation, no service calls and no persistent GPU changes.
4. Save `results.json` inside the work directory. The other outputs include raw inputs and CT caches under `data/`, stack arrays, coordinates, local scores under `maps/` and a recipe manifest. Allow roughly 12 GB of work space plus the Python environment. Files contain restricted data. **Keep this directory private.** No files are published or sent to an inference service.

The pipeline resumes complete files by name. Run only one process per work directory. Use a new work directory if you change inputs or scripts. For an offline score replay on a finished run, use `python score.py ../../reader-local/data ../../reader-local/maps ../../reader-local/replay.json`. No GPU or sibling import is required for scoring.

## Exact sampling

All boxes use zero-based top, left, height and width. They follow the [vctomo-ink protocol](https://github.com/keethesh/vctomo-ink/blob/2ebb4ec429808a4f546ca1aad31b0d3d50d42a61/render_and_score.py).

| Panel | Top | Left | Height | Width |
|---|---:|---:|---:|---:|
| w058a | 2816 | 640 | 1568 | 1920 |
| w058b | 2816 | 2560 | 1568 | 1920 |
| w060a | 640 | 2304 | 1408 | 1920 |
| w060b | 2560 | 1280 | 1536 | 1920 |

Interpolate each vertex coordinate bilinearly at (global row / 4, global column / 4). A vertex with any nonpositive coordinate is invalid. Transform the finite XYZ centers and recompute normals from the cross product of row and column gradients in the target frame. Sample 28 planes at offsets −13.5 through +13.5 times 8.64 µm divided by target pitch, 8.64 µm for A/B and 8.139 µm for C. Interpolate trilinearly in the target volume, round to the nearest byte and fill unsupported locations with zero.

Use forward planes 6 through 22 inclusive. Each 384² tile uses robust median/MAD normalization with 1st/99th percentile clipping. Use stride 192, append the last legal origin, and blend with a normalized nonperiodic Hann product floored at 0.001. Average probabilities over identity, Y, X and YX reflections after undoing the reflections. Compare truncated bytes from 255 × mean score. Scores are uncalibrated.

Use ink > 127 inside mask > 0. Unknown pixels never count as negatives. Retain all reviewed pixels, including unsupported ones. Compute ROC AUC with half credit for ties, stepwise average precision and the false-positive fraction at the first threshold achieving at least 80% recall. The latter includes all ties and may overshoot 80%. Report unweighted panel means. For each interval resample occupied 256-pixel blocks with replacement within each panel, partial blocks included, 2,000 draws. Use NumPy default_rng with seeds 0, 1, 2, 3 in table order and identical draws for paired methods. Intervals are descriptive within these annotated panels. Neither millions of independent observations nor independent new scrolls are implied.

## Versions and limits

The wrapper accepts the formatted [ScrollPhase source digest](run.py) `0f582a83128e2303ece3b4c8ea7f6a2b049d32ec7055920ea9acf5f9152067ae` and the original numerical implementation `a11288661a57bd1f9bbd2b29b018c7cc822b7f16a5dcecf429067c818fd8f8ed`, using LF-normalized source bytes. Both use parameters `a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1`. The wrapper checks the resolved model module on rendering. Supply the official trusted checkout. Neither its code nor its parameters are downloaded by this companion.

This software and analysis were implemented by AI coding agents without independent human technical review. The labels are refined annotations on edited surfaces with model assistance. The winding grids, labels, model and scan data are external dependencies with their own terms. This project does not reveal text, establish independent ink ground truth or enter any prize.

