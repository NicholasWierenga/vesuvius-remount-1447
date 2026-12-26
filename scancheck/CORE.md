# Original scan to remounted scan

This replay starts with native level-zero XYZ coordinates of PHerc1447 scan A (20250521151220) and predicts XYZ on C (20261223111419). B is the sharper reconstruction (20261223155235) of the original acquisition. Coordinates, matching eligibility and comparison locations come from the [frozen release](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5). All predictions are computed from existing maps. This command performs no fitting and has no network fallback.

## Local inputs

Use the checkout containing the unchanged release modules, its pinned comparison artifacts and its preexisting evaluation cache. The data directory needs `ck.json`, `relink.json`, the reviewed `harmalign.py` and `harm1447.json`, and the `old/0/blocks` and `dec/0/blocks` entries from that release. These are the compressed 64³ chunks used by the frozen comparison. The direct B to C comparator needs the separately [verified direct fit](../refit/DIRECT_FIT.md). Keep local outputs outside the source tree.

```sh
python -B replay_a_to_c.py --repo REPO --refit REPO/refit --data DATA --fit PRIVATE_DIRECT --out PRIVATE_CONTROLS
python -B test_a_to_c.py -v
```

Run those commands from the directory containing the scripts. For a split checkout supply the directory with the unchanged `direct_replay.py` as `--refit`. The reader validates the frozen inputs, imported comparison source, all original FFT rosters and all 1,056 decoded CT block reads by SHA-256. Each score record refers to an original, zero-based `site_index` from `sites.json`. No new CT matching or label sampling is performed.

## Six controls

| Key | Native path |
|---|---|
| `scrollphase` | Remount's original A to C transfer, including its A to B correction |
| `harmos_remount` | HARMOS A to B point mode followed by the loaded sharp Remount map B to C |
| `harmos_refit` | Same HARMOS coordinates followed by the two-way inverse of the directly fitted scroll-relink C to B map |
| `average` | Arithmetic mean of the two predicted C coordinates from the published direct alternatives |
| `relink` | Inverse of the published scroll-relink C to A map including its deformation |
| `ck` | Published ckchmod A to C map |

The callable interface `run(repo, data, fit, out, refit=..., scrollread=..., flagger=...)` accepts one more loaded A to C map and optional per-point diagnostic flags. Both callbacks receive a finite N × 3 float64 array. All prediction routes must return finite N × 3 values. Nonfinite outputs stop the run. Flags do not affect eligibility.

## Frozen endpoints

The 336 evaluation and 192 reserve attempts stay separate. The FFT endpoint is Euclidean distance to the frozen automatic correspondence in C voxels. `fft_status` comes from the original matcher. `fft_METHOD` contains eligible scores only, leaving rejected references blank. `attempt_fft_METHOD` preserves distances to the recorded coordinates even on rejected attempts, solely to check the numerical path. These rejected coordinates cannot supply the main endpoint.

The raw grid endpoint is within-site Pearson correlation. The existing `grid_for_site` function nominates the same lattice using the published prior maps. It keeps in-bounds A positions with positive raw source intensity. Every eligible C coordinate must lie in its frozen block's closed local range [0,63] on all axes. Common support uses all routes in the relevant comparison, before computing any scores. Trilinear sampling retains C intensities equal to zero. A site with fewer than 100 shared positions is `too_few`. A standard deviation below 2 in the source or any sampled method gives `low_contrast`. Other sites are `ok`. The grid endpoint is independent of FFT status.

| Private CSV fields | Meaning |
|---|---|
| `n_source` | Number of original positive A grid points |
| `old_shared`, `old_grid_status`, `old_grid_METHOD` | Intersection of the four published routes |
| `six_shared`, `six_grid_status`, `six_grid_METHOD` | Same grid after adding both HARMOS routes |
| `shared`, `grid_status`, `grid_METHOD` | Final comparison on the common support of every active route |

The four published FFT errors and original grid correlations are checked to absolute tolerances 1e−8 and 1e−7 respectively, with no relative tolerance. Original eligibility and shared-position counts must match exactly. Only 332 of 336 and 186 of 192 FFT observations met the preexisting gate. All original and six-way raw grid comparisons retained all 244,778 and 139,819 source positions across the two splits. This says nothing about whether the matching target is the correct physical sheet.

The private `comparison.csv`, `queries.npz` and `support.json` files contain all attempted sites, native coordinate arrays, source IDs, explicit support masks and checksums. Keep coordinate-bearing files local. Consult the [data credits](../DATA.md) for the Vesuvius Challenge CT collection, HARMOS, ckchmod and scroll-relink. AI coding agents implemented and checked this replay. No human reading or claim about ink accuracy follows from these registration endpoints.
