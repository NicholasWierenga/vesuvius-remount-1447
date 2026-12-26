# Which comparison sites share registration inputs?

The main comparison keeps the frozen evaluation cohorts. These masks provide a separate sensitivity check for overlap with native-resolution registration windows. They do not establish independence. Both workflows used coarse information from the whole specimen, and nearby structures can remain correlated.

## Scope

A is the original 116 keV reconstruction. B is a different reconstruction of the same acquisition. C is the 99 keV remount. The direct fit holds B fixed and moves C. To evaluate a B point in C, apply the backward map with the full inverse spline.

- **Competing fit.** Count every requested native B or C window recorded through return of the registration call, including unsuccessful attempts. The trace precedes the competitor’s separate held-out diagnostic. Compare half-open ranges in XYZ, reversing the logged ZYX axis order. Two windows intersect only if they share a voxel along every axis. Count each test site once, even when both frames overlap.
- **Remount.** Include every attempted calibration block in the original training split and dense extension, whether retained or rejected. There are 960 original triples and 3,718 additional B/C pairs. Each block is 64 voxels wide per axis. The B/C evaluation and reserve rows also have a separate check against the development blocks.
- **Coarser levels.** Multiplying the coarse request bounds by their downsampling factor gives an approximate spatial extent. It does not recover the exact filter footprint. The scale-32 previews cover the specimen. Native exclusions address requested geometric windows, without claiming separation of downloaded storage chunks, prior fits or coarser observations.

## Cohorts

| Study | Native comparison unit | Native overlap with direct fit | After excluding overlaps |
|---|---|---:|---:|
| Evaluation | B and C blocks | 5 of 336 | 331 attempted, 314 usable matches |
| Reserve | B and C blocks | 1 of 192 | 191 attempted, 174 usable matches |
| Normal displacement | C profile block and B center block | 0 of 527 | 527 attempted, 513 usable |
| Surface texture | Trilinear support in B and both candidate C positions | 2 of 1,536 | 1,534 |
| Original stricter texture subset | Same test on the original subset | 2 of 1,208 | 1,206 |

Neither candidate’s measured errors enter these decisions. The evaluation and reserve tables use each preassigned block in full, including rows without an accepted correspondence. The normal study actually samples A and C. Its C reference search stays inside the assigned C block. The B center block is a conservative location check. Texture also samples A and C. The common HARMOS B locations are an intermediate geometry check. Both affected texture windows intersect the requested boxes in each of the two C samplings as well.

For each texture position inspect all 2,601 points. A trilinear interpolation can give positive weight only to the Cartesian product of floor and ceiling indices on each axis. A bounding box can reject a distant request quickly. The final check uses individual points, excluding zero-weight neighbors at exact integer coordinates. No tested site overlapped the nominal Remount calibration blocks under these rules.

The original strict subset concerns separation from the registration project’s own listed blocks. Its definition stays unchanged. At the 256-voxel A grid the normal and texture samples use opposite parity. At 512 voxels the two studies share 255 occupied cells. The evaluation and reserve blocks also share 24 B and nine C cells at 512 voxels. Do not combine these studies as independent replications.

## Reproduce locally

Use the existing fit wrapper’s private directory containing `frozen.json` and `footprints.json`. The original texture masks can be regenerated from the six public meshes, three public reference maps and pinned Remount calibration using [the public texture pipeline](../texture-study/README.md). Its private `evaluation` directory contains `centers.npz` and the per-patch coordinate requests in `queries`. The published score summary alone lacks those coordinates. The new direct-fit overlap also requires the competing fit and access trace. Its final accepted landmarks alone cannot reconstruct all requested windows.

From the checkout root, with local paths set to the corresponding private work areas, run

```powershell
python -B refit/overlap.py --fit ../local/direct --job ../local/texture/evaluation --out ../local/exposure
```

Omit `--job` to audit only blocks and normals. The script reads no CT values and makes no network requests. It checks the original cohort and strict-mask digests. The aggregate summary indicates whether the trace and transform match the reference hashes. Keep the CSV rows and array file private. In `texture_masks.npz`, `strict` denotes the previously fixed subset, `eligible_disjoint` excludes both fits’ native overlaps and `strict_disjoint` intersects those masks. Apply these masks to the original sample order without replacement.
