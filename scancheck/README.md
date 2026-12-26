# Original scan to remount against a second direct fit

**On PHerc. 1447, Remount placed the original scan closer to the frozen automatic CT matches than the default scrollread fit.** Median discrepancy was 0.361 versus 0.885 C voxels on evaluation and 0.344 versus 0.850 on reserve. The comparison also found worse locations. Excluding every locally overlapping calibration window left too few observations to establish performance on unseen tissue.

The evaluation team [fixed the protocol](PROTOCOL.md) before receiving the new comparator. Another team generated one canonical `scrollread fit PHerc1447 second` with no test results supplied. This is an additional comparison after the Remount studies were known. It uses one specimen and previously studied sites. The numbers describe these calibrated workflows. They do not demonstrate physical ground truth, improved ink recovery, reading or a general advantage of one fitting algorithm.

[How to run](REPLAY.md) · [Fit provenance and rehydration](../scrollread-fit/README.md) · [Numerical receipt](validation.json) · [Exposure](EXPOSURE.md) · [Point validity](NATIVE.md)

## What an operator should check

Use the original 116 keV reconstruction A (20250521151220) as the source. VCTomo reconstruction B (20261223155235) requires a different input map. The 99 keV target C is 20261223111419. Native `Move` expects ZYX. Our [point checker](check_points.py) accepts XYZ and reverses the axes exactly once in each direction. No extra voxel scaling, half-index correction or rounding is applied. Mask holes before transforming a mesh, then check both physical domains. A finite output alone is insufficient. [Boundary checks](NATIVE.md) demonstrate this on the released archive.

## Same observations for all seven maps

Each map starts on A. HARMOS transfers a point into B before the indicated second stage. The direct scroll-relink refit is the [independent B→C comparator](../refit/README.md). The two published priors use the full ckchmod and scroll-relink transformations, averaged in C for the coordinate-mean route.

| Route | Evaluation FFT | Reserve FFT | Evaluation grid | Reserve grid | Texture |
|---|---:|---:|---:|---:|---:|
| scrollread second | .88484 | .84987 | .89283 | .89747 | .56199 |
| Complete Remount | .36096 | .34423 | .91901 | .92446 | .71102 |
| HARMOS + Remount | .35454 | .31397 | .91973 | .92575 | .71492 |
| HARMOS + direct scroll-relink refit | .54343 | .50797 | .90867 | .91329 | .70168 |
| Published coordinate mean | .76764 | .85316 | .90068 | .89493 | .64649 |
| Published ckchmod | .84533 | .87340 | .89329 | .89239 | .63116 |
| Published scroll-relink | .82803 | .89244 | .89330 | .88960 | .63751 |

FFT columns give median distance to a frozen 3D correspondence in 8.139 µm C voxels. Smaller is better. Grid columns give median raw CT correlation. Texture gives equal weight to six mesh means of fixed-position bandpass correlation. Larger is better for both image measures. The HARMOS + Remount hybrid had slightly stronger individual medians, but larger FFT p90 distances than complete Remount (.91841 versus .79535 and .74272 versus .73162). Both use the same Remount second stage. The best median alternative without the Remount field was HARMOS + direct scroll-relink refit.

### Complete Remount versus scrollread

Positive effects favor complete Remount. Take the median **after** subtracting each pair. For distance use scrollread minus Remount. For correlation reverse the subtraction.

| Endpoint | Usable / planned | Median paired effect | 95% height-band interval | Better / worse |
|---|---:|---:|---:|---:|
| Evaluation FFT | 332 / 336 | +.49185 | +.43994 to +.54416 | 292 / 40 |
| Reserve FFT | 186 / 192 | +.47619 | +.41520 to +.52636 | 163 / 23 |
| Evaluation grid | 336 / 336 | +.02011 | +.01425 to +.02751 | 269 / 67 |
| Reserve grid | 192 / 192 | +.01564 | +.01237 to +.02098 | 159 / 33 |

All 24 height-band medians favored Remount for each row. Intervals use 10,000 paired resamples of height bands. Resampling 12 adjacent pairs of bands also gave positive limits. The splits and endpoints remain separate. These marginal intervals have no study-wide adjustment for multiple comparisons. The [paired plan](PAIRED_PLAN.md) and [controls](CONTROLS.md) specify the comparisons.

Counts above one C voxel fell from 138 to 17 and from 74 to 7. Four locations newly exceeded one voxel on each split. The largest individual losses were .86539 and .65569 voxel. The ten unsuccessful FFT references still contributed raw grids. Every method used all 244,778 evaluation and 139,819 reserve grid positions. No zero-valued target intensities were removed.

## Surface transfer and distortion

Of 527 planned normal probes, 513 were usable. The median absolute discrepancy was .25366 C voxel for scrollread, .20051 for complete Remount and .18766 for HARMOS + Remount. Complete Remount improved 306 and worsened 207. Of the 106 scrollread cases beyond half a voxel, 74 moved inside the threshold. Another 28 moved outside, leaving 60. A normal projection cannot identify errors along the surface or prove the correct layer was matched.

All seven maps had complete CT support at all 1,536 [fixed texture sites](../texture-study/README.md). Every route transformed 3,995,136 sample positions. The complete Remount advantage over scrollread was **+.14904** with a simultaneous 95% band of +.13221 to +.16586 at 256³ cells and +.12958 to +.16849 at 512³. All six mesh means were higher, with 1,373 individual improvements and 163 regressions. The largest decrease was .36788. The original stricter subset retained 1,208 sites and gave +.14887. The advantage was +.03828 without filtering and +.14933 after averaging depth before filtering. Texture bands use 2,000 paired cell resamples per population, scale and metric, jointly over four contrasts. Overlapping mesh traces share cell weights.

No route triggered a sampled orientation reversal, undefined axis, obliquity above 10 degrees or perpendicular spacing error above 10% in the 2,419,200 interior stencils per route. For scrollread the 95th percentiles of the site maxima were .171 degrees and .178% spacing deviation. Small local distortions can coexist with a misplaced patch. See [geometry definitions](GEOMETRY.md).

## Where calibration and evaluation overlap

The sealed fit used two local levels, with 2,313 and 4,515 retained controls, and read complete coarse previews. We reconciled all 27,360 recorded window requests with 102,639 visits to 8,165 distinct storage cubes. All scrollread reads were at stored levels 3, 4 or 5. Excluding known native calibration overlap across the workflows left 327 and 185 accepted FFT locations, with paired gains +.49336 and +.47319. The corresponding texture contrast was +.14917 on 1,534 sites.

Adding local coarse request exclusions left only **4 and 7 accepted FFT matches**, no normal probes and six texture sites spanning fewer than six meshes. The more conservative local storage-cube exclusion left none. There is no full-height interval or six-mesh estimate on these restricted sets. Coarse overlap was extensive, so the native-only screen cannot establish unseen-tissue accuracy. [Both screens](EXPOSURE.md) are reported without replacing sites.

## Verification

A separate [numerical implementation](ORACLE.md) checked 390,260 original points. Maximum absolute component difference was 3.64 × 10⁻¹² C voxel. Physical-domain tests and support flags agreed. No evaluated texture point needed nearest-edge extension or interpolation from a forced-zero residual node. All 1,056 decoded CT blocks matched their original digests. An independent trilinear and convolution check at the first and last selected patch on each mesh agreed within 5 × 10⁻¹⁴ correlation units across all three texture measures.

The challenger fit took 219.2 seconds on its recorded CPU setup. The seven-arm evaluation took 129.6 seconds with existing caches on the evaluation host. These are different operations and do not compare fit speeds. The evaluation used the sealed calibration, with no refit, extra CT acquisition or parameter search. See [credits and terms](NOTICE.md). The software and these checks were prepared by AI agents without independent human technical review.
