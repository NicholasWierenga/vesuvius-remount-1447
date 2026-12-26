# A direct challenger on PHerc. 1447

[Four fixed CT sections](sections/README.md) · [Use the same points for both fitters](../fairfit/README.md) · [Compare original-frame routes](../scancheck/README.md)

**The sharper 116 keV reconstruction can be registered directly to the 99 keV remount with either tool.** We tested the public [scroll-relink registration code](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) on this pair with its remount search enabled. The new fit closed much of the gap to Remount 1447. Remount still agreed more closely with automated CT matches on both frozen splits. Its field and calibration are reusable.

This additional comparison was designed **after** the [earlier results](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5) were known. The challenger is a new direct fit using published software. The original coefficients, splits and results stayed frozen. No test outcomes were used to adjust either registration. The direct fit retained 216 final landmarks. Remount used 4,429. A local spline on those same 4,429 pairs performed similarly to Remount. These results support the utility of the supplied calibration. They cannot isolate the effect of the fitting algorithm.

[Reproduction commands](REPLAY.md) · [Fit settings and timing](DIRECT_FIT.md) · [Paired uncertainty](HEIGHT_STATS.md) · [Overlap audit](OVERLAP.md) · [Directions, sources and credits](PROVENANCE.md)

## Same sites, two image checks

B is VCTomo reconstruction 20261223155235, pitch 8.640 µm. C is reconstruction 20261223111419 after remounting, pitch 8.139 µm. B was fixed and C was moving in scroll-relink. To map a **B point to C** we use the full inverse nonlinear transformation. A separate control uses the strongest prior indirect route, the published B-to-original affine followed by the mean of the two public predictions in C.

| Measure and split | Usable / planned | Prior mean | Direct refit | Remount | Remount better / worse |
|---|---:|---:|---:|---:|---:|
| Median FFT distance, evaluation | 319 / 336 | .49471 | .42718 | **.20261** | 276 / 43 |
| Median FFT distance, reserve | 175 / 192 | .51184 | .40083 | **.21208** | 149 / 26 |
| Median raw-grid correlation, evaluation | 334 / 336 | .87896 | .88058 | **.89386** | 272 / 62 |
| Median raw-grid correlation, reserve | 190 / 192 | .87538 | .87573 | **.89342** | 160 / 30 |

Distance is the Euclidean discrepancy in C voxels from the same frozen automated 3D shift estimate. Lower is better. For the fixed raw CT grids higher correlation is better. Per-site comparisons count Remount against the direct refit. For the grids we decoded and verified 1,056 original CT blocks, recomputed the common interpolation support and retained 15 locations on each split with no accepted FFT match. One evaluation and three reserve grids lost some sample coordinates after adding the comparator. No lost location was replaced.

The median **paired** distance advantage was +.18848 C voxels on evaluation (95% interval +.17093 to +.22371) and +.21314 on reserve (+.13463 to +.26212). For correlation the paired gains were +.00643 (+.00496 to +.00935) and +.00597 (+.00410 to +.00865). These are medians of within-site differences. We resampled all 24 height bands together for each pair, 10,000 times. All 24 band medians favored Remount in each comparison. Results remained positive after removing native fit overlaps and under the wider local-read sensitivity in [the full tables](HEIGHT_STATS.md). Both methods used whole-specimen information at coarse scales.

The new direct fit also had a **worse** evaluation 90th-percentile distance than the old prior mean, 1.15188 versus 1.09682. Remount's evaluation p90 was .64667. The biggest individual Remount regression against the direct refit was .62481 voxel. On the same Remount correspondences, the local spline’s evaluation median was slightly lower than Remount’s (.20151 versus .20261), with the reverse on reserve (.21361 versus .21208).

## The competitor's own 80 windows

We also passed both maps to the [same upstream diagnostic](HOLDOUT.md) after fitting, with identical local affine evaluation and no second solve. Of 80 B windows, 78 yielded paired pre-shift measurements and 77 passed the match gate in each arm. Median pre-shift correlation rose from .88611 to .89699. Median additional shift fell from .31438 to .15748 **B voxels**. Remount reduced this shift at 60 windows and increased it at 17. Removing all eight windows whose read boxes touched requested Remount calibration blocks left 69 accepted out of 72 and 54 improvements. The [aggregate results](opponent_summary.json) preserve both denominators. This diagnostic uses the opposite frame’s voxel pitch from the main comparison.

## A practical transfer from original meshes

The initial step from the original A reconstruction (20250521151220) to B is fixed to HARMOS point mode for the two direct arms. The complete Remount A→C route uses its own A→B step. Both Remount routes share the B→C field.

| Evidence | Prior mean | HARMOS + direct refit | Complete Remount | HARMOS + Remount |
|---|---:|---:|---:|---:|
| Median normal discrepancy, 513 / 527 usable | .28078 | .23783 | .20051 | .18766 |
| Above half a C voxel, same profiles | 132 | 106 | 60 | 56 |
| Mean fixed texture correlation, 1,536 / 1,536 | .64649 | .70168 | .71102 | .71492 |
| Median C discrepancy on 48 external matches | .799 | .406 | .321 | .305 |

**Normal direction.** Against the direct refit, the HARMOS + Remount hybrid improved 305 and worsened 208 of 513 profiles. It moved 61 inside the half-voxel threshold and 11 outside. Its median paired reduction was .04914 C voxels (+.03113 to +.06819). The complete Remount route moved 66 inside and 20 outside. The [profile analysis](profile_summary.json) uses 10,000 resamples of whole occupied A-space cells at 256 and 512 voxels. This test measures only the normal component around a common search origin. It cannot distinguish some lateral errors or wrong-sheet matches.

**Local texture.** The direct refit materially improved over the public-coordinate average. With the shared HARMOS first step, Remount still gained +.013234 on the six-mesh mean, with a simultaneous 95% band of +.010704 to +.015764. The advantage was positive on all six meshes. Individual results included 1,042 improvements and 494 regressions. The [texture replay](TEXTURE.md) includes the original stricter cohort, both cell sizes, raw and projected controls and a separate native-overlap sensitivity.

**External correspondences.** All 48 automated locations set aside by ckchmod were usable. The hybrid was closer than the refitted challenger at 35 of 48 and the complete Remount route at 37 of 48. The hybrid's paired median reduction was .15467 C voxels (+.07822 to +.20920). The [48-site replay](external48_summary.json) uses 20,000 resamples of the twelve original depth strata. Three C windows intersected planned Remount calibration blocks. No C window or affine A→B proxy intersected a native refit window. The check is retrospective for Remount. See [the source protocol and original measures](../held-out-48/README.md).

## Cost and interpretation

The original challenger run took 615 seconds including its own diagnostic, transferring 3.516 GB of response bodies. We reused its frozen map and verified the four recorded artifacts. A matched end-to-end training cost for Remount is unavailable. On 32,768 fixed B coordinates, the two already loaded repository evaluators took median 49.82 ms for the refit inverse and 24.76 ms for the Remount field. This single-host timing excludes loading, selection, registration, transfer and scoring. It does not measure the upstream tool's application speed. See [exact workload and timing limits](DIRECT_FIT.md).

This is one physical scroll. The tests reuse anatomy, transforms and prior information. They should not be combined as independent replications. Spatial intervals are conditional summaries. There is no study-wide correction for the multiple comparisons. Automated image matches do not establish true alignment, readability or an ink-detection gain. OpenAI Codex and specialist AI agents prepared and checked this addendum. No independent human validation or adoption is claimed. See [credits](PROVENANCE.md) and the [project data terms](../DATA.md) and [notices](NOTICE.md).
