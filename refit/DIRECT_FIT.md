# Direct PHerc1447 registration comparator

Run [scroll-relink at revision 8f84ca9](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) on the same two native reconstructions used for Remount. This retrospective comparator uses no original-scan intermediate. It tests the two complete workflows. It cannot isolate model architecture, since their calibrations use different samples and different numbers of landmarks.

## Reproduction

Use a clean Git checkout of that exact revision in a separate directory, with no local edits. Review the source before running. The commands below assume the checkout is at `../scroll-relink`, the current directory is the Remount repository root, and `../local/direct` is a private destination. The driver neither installs a package nor changes the checkout. It checks the revision and the hashes of the imported modules before use.

Use a local Python 3.12 environment with the [main requirements](../requirements.txt) and `numcodecs==0.18.0` for scroll-relink. The optional timing script also uses `threadpoolctl==3.8.0`. The checked environment used Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, vc-delta3d 0.3.2, google-crc32c 1.9.1 and requests 2.34.2. See the [upstream requirements](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/pyproject.toml) for the complete package.

```sh
python -B refit/fit_direct.py --source ../scroll-relink
python -B refit/test_fit_direct.py -v
python -B refit/fit_direct.py --source ../scroll-relink --out ../local/direct --run
python -B refit/fit_direct.py --verify --out ../local/direct
```

Only the third command accesses scan data. The script calls the pinned `cli.link` with the same arguments as `register --scroll PHerc1447 --moving 20261223111419 --fixed 20261223155235 --remounted`, using a snapshot of the public catalog fields required for these two scans. It retains the default fit seed 0, no starting transform, the full rotation search, curved model and default inlier selection. The wrapper limits I/O to seven workers, caches HTTP responses, records read footprints and freezes the result before the upstream held-out check. The registration module still uses its own four workers. Use a single writer per cache.

The default cache is `OUT/cache`. Supply `--cache DIR` to reuse a separate one. To repeat with no HTTP requests, use a new private output directory and add `--offline --cache ../local/direct/cache` to the run command. A missing entry then stops the run. Retrying with an incomplete cache is possible with network access. Use a fresh result directory if a partial fit has already been written. The 6 GB payload guard stops new requests once the counter exceeds its threshold. It is not a hard limit on transport bytes or filesystem use.

## Exact schedule and acceptance

The [registration routine](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/scroll_relink/register.py) used the native pitch ratio 8.139 / 8.640, which gives a moving-pyramid factor of one. The initial search tested both flip states at 6-degree increments at 1/128, then refined by 2-degree steps within six degrees of the winner at 1/64. The winning rotation was 180 degrees at both stages. Measurements use 128-cubed windows, up to 35% zero content, minimum intensity standard deviations of 10 for B and 5 for resampled C, and a post-alignment correlation cutoff of .5. The two-way spline uses the negative-distance kernel and a final reported regularization of .0001.

| Level | Windows requested | Measurements | Above or at cutoff | Retained | Inlier radius parameter |
|---|---:|---:|---:|---:|---:|
| 1/8 | 60 | 50 | 50 | 50 | 40 |
| 1/2 | 90 | 87 | 87 | 87 | 12 |
| Native | 220 | 218 | 216 | 216 | 6 |

The radius is a parameter of the upstream robust fitting rule. The fit trace includes attempted reads even when a window failed screening. The stored native map uses the 216 final inliers. Training residuals are not the comparison outcome.

## Outputs and checks

- `frozen.json` contains the direct map, its inverse, fitted landmark pairs and stage history before the native holdout. The file stores XYZ coordinates. The fitted forward direction is moving C to fixed B. For the B to C comparison call `scrollphase.prior.apply_map(data, xyz, inverse=True)` with the full deformation. Using upstream `Bend.backward` requires XYZ to ZYX conversion on input and the reverse on output.
- `footprints.json` records the 729 fit-time read boxes, including coarse reads. Each entry contains scan letter `b` or `c`, scale, low ZYX and exclusive high ZYX. There are 220 full-resolution boxes per scan. The held-out test runs after the snapshot.
- `PHerc1447-20261223111419-to-20261223155235/transform.json` and `report.json` are the original upstream outputs. The final transform and freeze share the same mapping and landmarks. Their fit metadata differs. The final transform's generic model label alone does not identify the curved correction. Check the `deformation` object and its inverse.
- `fit_receipt.json` records the software environment, elapsed times, I/O counters and verification status from a new run. Keep all generated files private. The driver does not send a fit or its predictions anywhere.

The final reference fit retained 216 landmarks. The upstream holdout requested 80 windows using its separate default seed 1000. It returned 78 measurements, of which 77 met the 0.5 match threshold. The median residual shift for those 77 was 0.31438 B voxels. This test uses the fixed grid. Results measured on the C grid have different voxel units.

`--verify` checks an existing `frozen.json` and any present footprint, transform or report artifact. A new run requires all four. The reference Windows file SHA-256 is `001bef8915a3fe92ed67f1faeb19f1c0eccdb254954b3816ecc583d7f7f3a6fd`. With LF line endings it is `6c0b32536c71ea2fe4db6153486ab3a4d56670e5a0f2b983423d53ce9cdd5f51`. The portable check hashes parsed JSON with sorted object keys and compact separators. It sorts the footprint list while retaining duplicates and omits only the elapsed-time field from the upstream report. There is no numerical tolerance. Floating-point kernels and data revisions can affect results. Preserve a differing rerun separately and examine the discrepancy before using it as a reproduction.

## Cost accounting

The original run reported **615 seconds** including its native holdout and **3,516,289,997 response-body bytes** on a cold cache. It recorded 26,764 successful payloads, 338 absent shards and 3,754 cache hits. These counts exclude transport overhead and internal retries. File timestamps suggest about 522 seconds and 2,916,935,331 bytes through the fit freeze, followed by about 93 seconds and 599,354,666 bytes through completion. The split is reconstructed. Only the combined time and transfer counter were directly recorded for the original run. No comparative fit-speed or peak-memory claim follows.

## Applying the two fitted maps

After reproducing the [texture study](../texture-study/), supply its local `queries` directory and the verified frozen map. Use the [assessed Remount revision](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5) with unchanged evaluation modules, or point `--repo` at that checkout.

```sh
python -B refit/time_apply.py --queries ../local/texture/evaluation/queries --frozen ../local/direct/frozen.json --out ../local/apply_timing.json
```

The [recorded timing](apply_timing.json) uses the first 32,768 native B positions in C-order from the concatenated `B` arrays of `q00000.npz` and `q00012.npz`. A digest checks the ordered float64 coordinates. The two maps are loaded before timing. Each receives one warm-up and five measured calls in alternating order on the same points. All its timed outputs must equal the corresponding warm-up exactly. Threadpoolctl verified single-threaded numerical pools. The clock was Python's monotonic performance counter on Windows 11, Intel Core Ultra 9 275HX.

| Repository evaluator, B to C | Median ms | Min–max ms |
|---|---:|---:|
| Direct fit, full inverse via `apply_map` | 49.82 | 45.52–53.72 |
| Remount, `PHerc1447-sharp.old_to_new` | 24.76 | 24.69–28.65 |

This measures this repository's two application paths for one fixed batch on one host. It excludes fitting, model loading, I/O, validity checks outside the calls and any scoring. Upstream scroll-relink’s own map evaluator was outside the timed section. The query batch spans only the first part of the study.

## Credits

Registration and the built-in test are by [the scroll-relink authors](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add), under their [MIT license](https://github.com/milosontheGIT/scroll-relink/blob/8f84ca91150cd7cf9eed69a6edddf4a14f742add/LICENSE). The wrapper uses the separately obtained source. The [PHerc1447 CT volumes](https://scrollprize.org/data_browser/PHerc1447) are from the Vesuvius Challenge open collection. See [data credits and terms](../DATA.md). The published code contains no fitted transforms, raw CT, private caches or correspondences. AI coding agents prepared this driver and audit. They checked the existing fit, ran synthetic wrapper tests and timed the loaded maps. They did not repeat the full registration when preparing this packet.

