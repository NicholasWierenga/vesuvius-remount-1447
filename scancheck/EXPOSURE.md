# Calibration overlap and interpolation support

**The main comparison retains every attempted site.** The extra masks test sensitivity to shared registration inputs. The native-resolution exclusion leaves most sites, but only four evaluation and seven reserve matches survive the combined local-window exclusion. Those samples do not cover all 24 height bands.

## Which locations remain?

Counts are attempts with usable FFT matches in parentheses for the first two columns. The third column counts normal-profile attempts, with usable profiles in parentheses. Each comparison uses the same kept locations for every map.

| Selection | Evaluation | Reserve | Normal profiles |
|---|---:|---:|---:|
| Full frozen cohort | 336 (332) | 192 (186) | 527 (513) |
| Exclude recorded native overlap | 331 (327) | 191 (185) | 527 (513) |
| Exclude local scrollread windows alone | 10 (8) | 8 (7) | 0 |
| Exclude combined local request windows | 5 (4) | 8 (7) | 0 |
| Exclude combined local storage coverage | 0 | 0 | 0 |

Each combined local request subset includes one rejected boundary peak. The usable FFT matches cover just four and six bands respectively. The five and eight original raw grids were valid and cover five and seven bands. Combining the previous direct refit’s local windows with the scrollread windows removes five additional evaluation attempts. The original Remount calibration blocks have no direct overlap with these attempted comparison blocks. These are geometric checks only. Do not treat a retained subset as a new independent study.

## Two complementary traces

The pinned [scrollread registration](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/move.py) maps A, the original 116 keV grid, to C, the separately mounted 99 keV acquisition. B is a reconstruction of the same projections as A. The complete level-5 previews cover the specimen and are reported separately. Levels 4 and 3 supply the local comparisons. Both passes and rejected windows count.

| Stored level | A logical requests | C logical requests | A distinct storage cubes | C distinct storage cubes |
|---|---:|---:|---:|---:|
| 3, local | 9,030 | 9,030 | 2,915 | 3,449 |
| 4, local | 4,626 | 4,626 | 555 | 646 |
| 5, whole preview | 24 | 24 | 300 | 300 |

The logical trace records each requested half-open ZYX window and its clipped native limits. The cube inventory instead supplies native half-open XYZ extents. A storage cube at level L spans 64 × 2ᴸ voxels per axis before clipping. It may extend beyond the requested window. Sparse and missing-shard entries count toward possible exposure. Mapping all 27,360 logical boxes to storage recovers all 102,639 visits, including their multiplicities at each of 8,165 addresses. No level-0 storage fallback was observed. Coarse box extents describe the corresponding native coordinates, without identifying the exact support of reconstruction filters.

## Mask definitions

[The exposure module](exposure.py) returns Boolean arrays in the original row order. True keeps a site. Whole previews never enter the local masks.

- `disjoint_known_native` removes all attempted calibration blocks in the original training split and dense extension and every recorded native request from the [direct B-to-C refit](../refit/OVERLAP.md). That trace precedes the competitor’s separate holdout test.
- `disjoint_native` adds scrollread’s native storage including possible fallback. `disjoint_requested_native` instead adds its logical level-0 requests. All three native masks coincide in this run.
- `disjoint_requested_local` adds the two workflows’ local coarse requests to native exclusions. `disjoint_local` substitutes scrollread’s larger touched storage-cube extents for its logical windows. An empty sensitivity population gives no estimate.

Probes use their preassigned 64³ A and C blocks. Normal profiles use blocks containing the original vertex and target search center. Both include the B location as a conservative proxy. Texture checks all 2,601 sample points per patch, including intermediate HARMOS B positions and all seven C predictions. At least one positive-weight trilinear corner must be inside a box for a hit. Exact integer coordinates have one contributing voxel on that axis. B is an intermediate map location and need not supply any scored intensities.

Accepted knots alone cannot recover rejected searches or prior passes. Counts within 64 voxels of an accepted A location or its desired C position use maximum-coordinate distance and never change eligibility. The comparison uses nominal probe centers, normal profile source and search centers, and the A center and scrollread target for texture. Unlogged fitting exposure of other published maps remains unknown.

## Physical and interpolation limits

A physical point must be finite and lie between zero and shape minus one, inclusive, on each native axis. The residual field uses nearest-edge extension outside its own lattice. Its stored interpolation spacing can differ from the calibration search spacing. A residual node is forced to zero unless a retained control lies strictly within six lattice spacings in Euclidean distance. The any-node and all-node flags describe whether positive-weight contributors are forced to zero. A learned displacement may also equal zero. These flags do not change eligibility.

## Reproduction

**For a new fit**, use [the verified-workspace command](REPLAY.md#compare-a-fresh-fit-to-the-original-study). The benchmark compares the exact model arrays, decoded cube identities and request counts, and checks all logical windows with repetitions. Read order and the number of cache misses can differ between runs. The direct call and byte digests below refer only to the archived run.

Use the [fit reproduction instructions](../scrollread-fit/README.md) and the direct refit’s independently generated access trace. Pass the saved transform, storage CSV, checkout root, direct refit directory and logical trace to `Exposure(fit, touches, root=root, refit=refit, boxes=boxes)`. The CSV component alone cannot recover requested windows. Its summary field `requested_windows_known` refers to that component alone. The separate `logical_trace` record reports whether request and storage records reconcile. Without the necessary trace, omit the corresponding mask.

The reader verifies both sealed byte digests. Keep access logs, coordinate arrays and per-site masks local. Only aggregate diagnostics are needed for reporting.

| Input | SHA-256 |
|---|---|
| PHerc1447-touches.csv | `aeeacc4c53447387598c439df6b65bf250065603ebc169da45a4e5559a097d48` |
| boxes.jsonl | `95d88e33cb30a0dfd6a8fd9db151d81cab6501d0f1fd582ae8903747a8b010c3` |
