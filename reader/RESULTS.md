# Reader v3 results on PHerc1447

**The 99 keV registration comparison is inconclusive.** Switching from scroll-relink to ScrollPhase changed equal-panel AUROC by +0.00229 [−0.00064, +0.00564]. Average precision changed by +0.00057 [−0.00346, +0.00493] and the false-positive fraction at 80% recall by −0.01428 [−0.02816, +0.00848]. These results do not establish improved ink detection or legibility.

## Paired agreement with the released annotations

The same forward mirror reader evaluated 6,879,459 reviewed pixels, including 1,722,048 positives. All values in this report come from the matched batch-4 runs. [Detailed scores, class counts and intervals](results.json) · [Methods](README.md) · [Data credits](NOTICE.md)

| Stack and path | w058a AUROC | w058b | w060a | w060b | Mean AUROC | Mean AP | Mean FPR80 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.85997 | 0.89303 | 0.75697 | 0.84305 | 0.83826 | 0.70207 | 0.30182 |
| VCTomo via scroll-relink | 0.84892 | 0.89834 | 0.76787 | 0.85929 | 0.84360 | 0.72282 | 0.28284 |
| VCTomo via HARMOS | 0.84728 | 0.89838 | 0.78005 | 0.85823 | 0.84598 | 0.72370 | 0.29154 |
| 99 keV via scroll-relink | 0.84057 | 0.87214 | 0.74892 | 0.82692 | 0.82214 | 0.67267 | 0.34751 |
| 99 keV via ScrollPhase | 0.84743 | 0.87687 | 0.74331 | 0.83010 | 0.82443 | 0.67324 | 0.33323 |
| 99 keV via HARMOS then ScrollPhase | 0.84577 | 0.87696 | 0.74376 | 0.83160 | 0.82452 | 0.67355 | 0.33037 |

AP is average precision. FPR80 is the fraction of reviewed negatives called ink at the first tied score threshold reaching at least 80% recall. Lower is better for FPR80. Thresholds vary by panel and method. These are ranking checks, not a deployed confidence cutoff.

- ScrollPhase improved AUROC on three of four 99 keV panels and regressed on w060a. The separately summarized w060 difference was −0.00122 [−0.00472, +0.00257].
- HARMOS followed by ScrollPhase changed 99 keV AUROC by +0.00239 [−0.00064, +0.00552] versus scroll-relink. Direct ScrollPhase minus the hybrid gave −0.00010 [−0.00123, +0.00111].
- On the sharper reconstruction, HARMOS minus scroll-relink gave +0.00238 [−0.00036, +0.00516] AUROC. The FPR80 point estimate increased. Both sharper-volume readers had higher mean AUROC than any of the three 99 keV routes.

## Checks and limitations

The initial scroll-relink 99 keV run used batch 6 and ScrollPhase used batch 4. Repeating the comparator at batch 4 changed individual panel AUROCs by at most 0.0000031. All six paths here share the same batch setting and use every original supervised pixel. Of these, 1,203 in w058a and 583 in w058b had zero support in every stack. No entire inference tile was empty among the 1,620 scheduled tiles. The 28-layer samplers were independently checked against cached CT cubes at selected points. Such checks establish implementation agreement at those points, not geometric accuracy.

Intervals are paired 95% block percentiles. The two w058 panels touch, and w060a and w060b come from the same winding. All four cover only one scroll. Its available annotations were refined with model assistance. The original 99 keV comparison was specified before seeing ScrollPhase outputs. The HARMOS and hybrid comparisons were added later and are exploratory. These conditional intervals are unadjusted for multiple comparisons. This comparison used frozen Reader v3 weights and performed no training or fine-tuning. No text was transcribed or reviewed. This software and analysis were produced by AI coding agents.

