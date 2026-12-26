# The direct competitor’s 80 windows

This supplementary, retrospective check uses the diagnostic from [scroll-relink 8f84ca9](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/register.py). Its sites, image matcher and reporting units differ from the Remount correspondence benchmark. The [Remount adapter](../interop/relink.py) supplies the same local affine API for both maps.

Run these commands from the Remount repository after the [direct-fit driver](DIRECT_FIT.md) has produced a private fit and retained its cache. Supply `--cache PATH` if the cache lives outside `FIT/cache`. The comparison uses the same environment as the fit plus tifffile. The synthetic test needs only NumPy. The offline replay uses one numerical thread and reads chunks sequentially. AI coding agents prepared the script and verified it on the cached fit.

```sh
python -B refit/test_opponent_holdout.py
python -B refit/opponent_holdout.py --source ../scroll-relink --fit ../local/direct --out ../local/opponent.json
```

The script requires the frozen two-way fit and the original source and site manifests. It checks each retained upstream fixed center, residual shift and post-shift normalized cross-correlation (NCC) against the original report. Each shift component must differ by less than 0.00001 B voxels and NCC by at most 0.000001. A SHA-256 digest also verifies the names and content digests of all 5,292 distinct cache entries read. It reads local cached ranges only and writes aggregate JSON. Keep all fit, cache and per-location data private. Only aggregate metrics are included here. The [data credits and terms](../DATA.md) apply.

## Selection and measurement

The fixed grid B is the sharper 116 keV reconstruction (20261223155235). The moving grid C is the 99 keV remount (20261223111419). Scroll-relink divides tissue cells from its 1/32 map into 24 groups by height. Its seed 1000 generates 320 candidate native B windows. Keep the first 80 with center separation at least 128 in the maximum coordinate difference from every final matched B block. All 216 final matches were inliers. The script checks the ordered origins against a digest of the original sequence of integer ZYX triples.

Both solvers provide `near(center, 64)` at the same center, 63.5 voxels from each low corner. Each local C-to-B affine is inverted to resample C onto the same 128³ B window. The position and radius are fixed before the image check. The matcher receives neither fitted landmarks nor a new starting estimate from another arm.

- Discard a measurement if either window has more than 35% zeros, B has standard deviation below 10, or resampled C has standard deviation below 5. Report each arm’s failures against all attempted windows.
- Compare pre-shift windowed NCC wherever both measurements exist. Higher is better. For residual shift, require both post-shift NCC values to be at least 0.5. Lower Euclidean length is better. The units are **B voxels of 8.640 µm**. The primary correspondence benchmark uses the other grid.
- The second view excludes any overlap of the B window or either padded C read box with any 64³ calibration cube. This includes all 960 regular training requests and 3,718 dense requests, even when matching failed. Each read box is half open. Merely touching a boundary incurs no exclusion. No removed site is replaced.

The check is conditional on the selected tissue, direct solver and matcher. Overlap at coarser scales, spatial correlation, wrong-sheet peaks and failed measurement remain possible. Local residual shift is a registration diagnostic on one specimen. It cannot establish true geometric displacement, legibility or improved ink detection.
