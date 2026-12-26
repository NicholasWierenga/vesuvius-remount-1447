# Interpreting the PHerc. 841 surface benchmark

**Start with coverage.** Compare maps at the same eligible vertices. Report exclusions and losses for each grid. The published fine grids were transferred with R2, so agreement with their coordinates cannot independently establish winding identity.

| Measure | What to look for | What can mislead |
|---|---|---|
| **ΔV, primary** | V is signed correlation of local texture after filtering along the two surface tangents, with no shift search. Positive ΔV means higher V for the candidate than for the named comparator. | A pooled improvement can hide a loss on one grid or fewer usable sites. |
| **Normal correlation** | At each map’s predicted position, subtract each ray’s mean over depth and pool the nine rays for one signed correlation. Higher means closer agreement in depth variation. | A shared mask boundary can dominate every ray. Check the [positive interpolation support analysis](../SUPPORT.md) separately. |
| **Normal residual** | On accepted [R2 lag references](PLAN.md), take the absolute difference between the signed reference lag and the candidate’s normal displacement from R2. Multiply F2 voxels by 9.612 for micrometers. Smaller means closer to that local reference. | The R2-centered search can favor R2. Tangential error is invisible. Retain out-of-range predictions and report refusals. |
| **Ridge-switch warning** | A [switch](../stability/PLAN.md) requires at least seven rays to land within 2 F2 voxels of a rival on the same side and at least 1 voxel closer to it than to the R2 crest. | R2 itself could be wrong. A switch could be a correction. Missing rivals, ambiguous votes and crossings cannot clear a site. |

Apply the [frozen comparison rule](../PLAN.md) to ΔV. Average paired differences within each grid, then weight the three grid means equally. A gain over both nonlinear controls requires both simultaneous lower bounds above zero and no loss of usable sites against either control. If texture improves while a ridge switches, flag that site for review.

**Synthetic counterexample.** Move the intended target one period along a stack of identical ridges spaced 20 F2 voxels apart. The intensities repeat exactly. The ±12-voxel search misses the intended copy and accepts zero lag with normal correlation 0.999893. Every contributing voxel is positive. This [toy case](CONTROL.md) shows why even strong local agreement cannot identify the sheet.
