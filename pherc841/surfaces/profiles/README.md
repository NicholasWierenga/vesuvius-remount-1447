# Normal profiles on the PHerc. 841 surface panel

These secondary diagnostics compare a survey CT profile with a mapped fine-scan profile. **The fixed correlation describes the supplied placement. The lag search estimates a local offset relative to R2.** Neither can identify a winding on its own. For the primary texture endpoint see the [surface plan](../PLAN.md).

[Measured results](RESULTS.md) · [Interpretation guide](interpretation.md) · [Frozen profile plan](PLAN.md) · [Positive support](../SUPPORT.md) · [Synthetic counterexamples](CONTROL.md) · [Ridge-switch plan](../stability/PLAN.md)

## Run the checks

From `pherc841/surfaces/`, with NumPy, SciPy and pytest installed, run the following commands. They use generated arrays and print their results without writing any files.

```sh
python -B -m pytest -p no:cacheprovider -q profiles
python -B -m profiles.synthetic
python -B -m profiles.adhoc_positive_qa
```

To check existing benchmark summaries, supply the two JSON paths to `python -m profiles.qa_scores SUMMARY_JSON MEAN_POINT_JSON`. This checks aggregate denominators, grid means, win/loss totals and residual units. Equal counts alone cannot verify that individual memberships match.

## Score one site in memory

```python
from profiles.profile_check import grids, support_bounds, sample, center_score, score
from profiles.positive import all_positive

d, f, normal_f = grids(d_xyz, u, v, normal, d_to_f0)
d_lo, d_hi = support_bounds(d)
f_lo, f_hi = support_bounds(f)
# First check that all required interpolation support is available and authorized.
a = sample(d0_zyx, d, d_origin_xyz)
b = sample(f2_zyx, f, f_origin_xyz)
fixed = center_score(a, b[24])
diagnostic = score(a, b)
fixed_positive = (all_positive(d0_zyx, d, d_origin_xyz)
                  and all_positive(f2_zyx, f[24], f_origin_xyz))
lag_positive = fixed_positive and all_positive(f2_zyx, f, f_origin_xyz)
```

The external callback maps all 297 positions from D0 to F0 in XYZ voxel-center coordinates. Supply full nonlinear R2 for the reference. Volumes have ZYX array order. Origins are absolute XYZ indices of the first voxel in each crop. The 33 depths and nine rays produce a D grid of shape (33, 9, 3). F2 has 49 lag positions with the unshifted grid at index 24. Each additional map uses its own unshifted F2 coordinates for fixed scoring. No lag search is applied to improve a map's fixed score.

`support_bounds` returns inclusive limits. `sample` accepts an optional Boolean `valid` mask, marks missing support with NaN and retains valid zeros. Check block roles and availability separately. For the stricter comparison require all positive-weight interpolation neighbors to be positive and retain the original contrast criteria. Intersect support across all compared maps without removing individual depths or rays.

`center_r` can remain available when localization fails. Count each refusal and leave its lag missing. Positive lag means sampling farther along the mapped positive normal. The direction convention leaves CT polarity unchanged. See [the synthetic controls](CONTROL.md) for failures that survive a positive-support check.
