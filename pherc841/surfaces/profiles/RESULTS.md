# Secondary profile results

On the [fixed PHerc. 841 panel](../PLAN.md), the candidate had slightly higher mean signed normal correlation than both nonlinear controls. With strictly positive interpolation support, the atlas had the highest mean. The atlas also had a smaller median and 90th-percentile normal residual than the candidate in both comparisons. These secondary measures do not establish a consistent gain or anatomical accuracy.

## Correlation at the supplied position

The signed normalized cross-correlation (NCC) pools depth-centered samples from nine rays. Higher values indicate stronger local agreement. The table averages within each of three grids, then weights the three means equally. Each row compares the same sites across methods. The last columns count sites with higher and lower candidate NCC. There were no ties.

| Support | Sites / 97 | R2 | Atlas | Candidate | Higher / lower vs R2 | Higher / lower vs atlas |
|---|---:|---:|---:|---:|---:|---:|
| Original | 94 | .88212 | .88370 | .88396 | 54 / 40 | 51 / 43 |
| Positive taps | 85 | .88338 | .88565 | .88511 | 47 / 38 | 45 / 40 |

All three nonlinear maps lost three sites to low target contrast. The [stricter check](../SUPPORT.md) excluded nine additional sites. The three grid counts fell from 34, 34 and 26 to 31, 33 and 21. The bare R2 inverse affine lost four sites to low target contrast. Each of the two other affine controls lost three. Adding all affine controls reduces common support to 93 sites, or 84 under the positive check.

## Displacement against the R2-centered reference

The [lag diagnostic](PLAN.md) accepted 86 of 97 sites. It refused four for ray disagreement, three for low target contrast, two for weak peaks, one for competing peaks and one for nonpositive center correlation. The complete positive lag grid was available at 87 sites. Its intersection with the accepted references contained 79. Each method retains every reference in its comparison, including trial displacements beyond the search window.

The residual is the absolute difference between the signed R2 reference lag and the signed normal displacement of the trial from R2. Multiply F2 voxels by 9.612 to obtain micrometers. Values below are medians and 90th percentiles across sites. Smaller values mean closer agreement with this local reference.

| Prediction | 86 sites, median / P90 in µm | 79 positive sites, median / P90 in µm |
|---|---:|---:|
| Full R2 | 1.246 / 4.323 | 1.291 / 4.444 |
| Full atlas | 1.142 / 3.937 | 1.152 / 4.033 |
| Candidate | 1.237 / 4.150 | 1.241 / 4.353 |
| Coordinate midpoint, exploratory | 1.083 / 3.900 | 1.100 / 4.028 |

The candidate had smaller residuals than R2 at 44 sites and larger ones at 42. Against the atlas the counts were 38 and 48. Under positive support these became 42 and 37 against R2, and 35 and 44 against the atlas. The midpoint averages the R2 and atlas predicted coordinates. It was added after the public-control replay as a point-only sensitivity, outside the original decision rule.

## Coordinate sensitivity

The canonical F2 conversion is `(F0 + 0.5) / 4 - 0.5`. Using `F0 / 4` instead shifts each axis by +0.375 F2 voxel. This secondary comparison requires common eligibility across both conventions and all three nonlinear maps. Its denominators therefore differ from the first table.

| Support and convention | Sites | R2 NCC | Atlas NCC | Candidate NCC |
|---|---:|---:|---:|---:|
| Original, canonical | 93 | .89381 | .89530 | .89564 |
| Original, F0 / 4 | 93 | .84615 | .85011 | .85765 |
| Positive, canonical | 84 | .89620 | .89837 | .89793 |
| Positive, F0 / 4 | 84 | .84903 | .85331 | .85970 |

The canonical convention yielded higher mean NCC for every map on these matched sets. The R2-centered reference can favor its own placement, and shifts along a tangent can escape a normal-only check. [Shared mask edges and repeated layers](CONTROL.md) can mimic a strong match. The [interpretation guide](interpretation.md) explains how to read these outcomes alongside texture and ridge-switch warnings.
