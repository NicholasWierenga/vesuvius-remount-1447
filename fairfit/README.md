# Reuse the PHerc. 1447 calibration in scroll-relink

**The 4,429 public landmark pairs work in a second registration tool.** With the unchanged scroll-relink fitter, switching from its 216 direct landmarks to the Remount calibration reduced the median distance to a local CT match from 0.427 to 0.248 voxels on evaluation and from 0.401 to 0.258 on reserve. Changing the fitter on the same landmarks made a smaller difference. This is a retrospective analysis of the [existing results](../METHODS.md), with no new blind test.

## Build a two-way map without downloading CT

From the Remount repository root, use the [project environment](../requirements.txt) and a separate, inspected, clean Git checkout of [scroll-relink at 8f84ca9](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add). Choose a fresh private destination.

```sh
python -B fairfit/fit_bend.py --source ../scroll-relink --check
python -B fairfit/fit_bend.py --source ../scroll-relink --out ../local/fairfit
```

The second command uses the upstream `bend.fit` and `transform_file.write` routines. It produces `PHerc1447-20261223111419-to-20261223155235/transform.json` under the chosen destination. The native file stores C → B and a separate B → C inverse. For a sharper 116 keV point in B, call **`Bend.backward` with ZYX**. See [example, resource notes and replay](REPLAY.md). This is a new scroll-relink fit to the public landmarks. The [existing adapter](../interop/README.md) evaluates the released Remount field.

## Same points, two fitters

The original FFT reference accepted 319/336 evaluation sites and 175/192 reserve sites. Distances below are in 99 keV C voxels of 8.139 µm. Each row gives both methods the identical B and C coordinates. Remount here means the continuous, equal-weight smoother. The 216-point file supplied no per-point correlations. Positive gain is the median within-site reduction in distance under that smoother.

| Landmark source | Test | Bend median / P90 | Remount median / P90 | Paired gain [95% interval] | Closer / farther |
|---|---|---:|---:|---:|---:|
| Direct 216 | Evaluation | 0.427 / 1.152 | 0.401 / 0.986 | 0.017 [0.005, 0.034] | 181 / 138 |
| Direct 216 | Reserve | 0.401 / 0.951 | 0.396 / 0.926 | 0.011 [−0.009, 0.028] | 94 / 81 |
| Remount 4,429 | Evaluation | 0.248 / **0.615** | 0.203 / 0.645 | 0.035 [0.024, 0.042] | 210 / 109 |
| Remount 4,429 | Reserve | 0.258 / 0.505 | 0.209 / 0.484 | 0.039 [0.028, 0.048] | 120 / 55 |

**Bend had the lower evaluation P90 on the dense set.** The direct-216 reserve interval includes zero. The dense Remount smoother lost 109 evaluation and 55 reserve comparisons. Intervals resample 24 whole height bands 10,000 times. They describe this scroll only.

## What changed with coverage

![Median distance to the same accepted test locations for both fitters using 216 direct landmarks, 24 balanced 216-point draws and all 4,429 public landmarks](landmarks.png)

In 24 fixed subsamples of the Remount data, each with nine points per height band, Bend's median of evaluation medians was 0.429 and Remount's was 0.402. On reserve those values were 0.395 and 0.384. Neither fitter at 216 points matched its own dense median in any draw. These are repeat fits to overlapping data. Landmark location, density and measurement procedure vary between the original sources, and the workflows have different acquisition and computation costs.

The released Remount lattice scored 0.203 and 0.212 on the two splits. It uses correlation weights and precomputed spline coefficients. The [earlier 40-neighbor spline](../METHODS.md#additional-controls) essentially matched it. These comparisons support reuse of the calibration. Agreement with an automated local match cannot establish physical sheet identity, a better mesh or an ink-detection gain.

[Protocol](PLAN.md) · [All medians, tails and worst sites](evidence/performance.csv) · [Paired changes and overlap checks](evidence/paired.csv) · [Subsampling](evidence/draw_summary.csv) · [Full workflows](../refit/README.md) · [Attribution](REPLAY.md#credits-and-use)

CT-derived evidence from Giorgio Angelotti et al., Vesuvius Challenge (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Codex AI agents implemented and verified this analysis. No independent human review is claimed.
