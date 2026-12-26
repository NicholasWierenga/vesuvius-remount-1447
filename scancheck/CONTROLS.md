# Six control routes on the original A grids

This preflight was completed before opening the new scrollread archive. The original A source gives different distances from the [earlier B-source study](../refit/README.md). All arms below start from A at native 8.640 µm. Every discrepancy is measured in native 8.139 µm C voxels against the original automatic reference.

| Route | Eval median | Eval p90 | Reserve median | Reserve p90 | Texture V |
|---|---:|---:|---:|---:|---:|
| Remount A→C | .360956 | .795348 | .344231 | .731617 | .711024 |
| HARMOS + Remount | .354544 | .918406 | .313969 | .742723 | .714918 |
| HARMOS + direct scroll-relink | .543426 | 1.255683 | .507967 | 1.156191 | .701684 |
| Published coordinate mean | .767637 | 1.529411 | .853164 | 1.425305 | .646493 |
| ckchmod | .845329 | 1.781268 | .873404 | 1.625291 | .631159 |
| Published scroll-relink | .828026 | 1.612856 | .892438 | 1.641515 | .637508 |

Each route produced finite coordinates at 332/336 usable evaluation and 186/192 usable reserve matches. The ten rejected matches remain in the roster. All 528 correlation grids passed before adding the challenger. The six-way intersection held all 244,778 evaluation and 139,819 reserve samples. The study verified every one of 1,056 original decoded block hashes. Each control retained the 513 accepted normal probes of 527 attempts. All 1,536 texture sites had complete CT coverage.

The geometry check measured 1,575 centered stencils per patch. The six controls showed no nonpositive orientation or undefined axis. No site exceeded 10 degrees of obliquity or 10% perpendicular-spacing deviation. Across methods the 95th percentile of each site's maximum obliquity ranged from .066 to .522 degrees. Small distortion does not establish correct registration.

The stronger median or correlation of a particular control was not used to change the primary comparison. The full A→C route gave smaller p90 distances than the HARMOS + Remount hybrid in both splits. Both routes share a B→C field. The hybrid replaces only the first stage. These outcomes are shared-specimen observations and give no evidence about legibility.
