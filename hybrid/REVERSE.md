# Reverse points and refusals

The CSV command with `--source-id 20261223111419` estimates original A positions from remount C coordinates. Use known A positions whenever possible. **A small forward discrepancy does not prove a unique inverse or a correct sheet.**

## What changed

The forward calibration is unchanged. The numerical reverse uses three additional checks.

1. Invert the full B→C field with the [parent solver](../scrollphase/model.py) update and tolerances, stopping each row independently. A slower neighbor no longer dictates another row’s iteration count. The paired estimates still depend on finite-precision arithmetic.
2. Start with the [public four-step HARMOS point inverse](../reader/harmos.py). Check the intermediate and final frames. For any row that misses closure, continue the same correction, at most 12 further steps on unresolved rows. Both B and C must reproject within **0.0001 voxel in every component**. The tolerance does not bound error against the original A coordinates, especially after float32 storage.
3. At every tested inverse estimate refuse A positions within 1.30 lateral voxels of detector XY (4171, 4171). Also refuse C re-projections within 10⁻⁸ voxel of the first or last center on any axis. This deals with last-bit boundary flips. Coordinates are never clamped.

## Why the axis matters

The pinned angular jump table has nonzero entries even in its innermost radial row. Rotation and phase depend on the angle around the detector axis. Two synthetic original points 0.33875 A voxel apart produced B and C positions agreeing within 10⁻⁸ voxel. Four-step verification previously accepted a different source. Extending the iteration alone cannot resolve that ambiguity. See [the regression](test_reverse.py).

The 1.30 radius is a conservative exclusion for this particular calibration. In a coefficient analysis of the continuous HARMOS **point** map, two positions mapping to the same B can differ laterally by at most 0.53 voxel. If one radius is at least 1.30, the exact polar chord bounds the angular change by 1.014 times the lateral separation in the inner region. Combining the tabulated slopes with the remaining field terms gives a contraction factor below 0.883 there and below 0.326 beyond radius 4. This rules out another exact preimage of that B in the mathematical field. It does not prove that an approximate estimate solves the equations, that the solver will converge, or that the floating-point computation is injective. The guard can refuse a point that does have a unique solution.

## Reading a refusal

A failed point list writes **no output**. The input and any existing destination remain intact. Data errors report a zero-based point `index` and one-based `csv_record` including the header. A quoted newline inside a field does not create another record. A solver failure attributable only to a group gives a record range. The messages omit point IDs and XYZ values.

| Code | Action |
|---|---|
| `A_BOUNDS`, `B_BOUNDS`, `C_BOUNDS` | Verify native level-zero XYZ, volume ID and coverage in that frame. C also includes the boundary check above. |
| `NEAR_AXIS` | Keep the C point separate and consult the original A geometry if available. Do not choose an inverse by its cycle error. |
| `SHARP_INVERSE`, `INVERSE_CYCLE` | A solver or forward check failed. Keep the source. Check frame and calibration before another run. |
| `VOLUME_ID`, `BAD_NUMBER`, `COLUMNS`, `HEADER` | Correct the identified input record or header and resubmit the complete list. |

## Reproduce

Run `python -m pytest -q hybrid` with `PHERC1447_CACHE` set to the folder containing the pinned `harm1447.json`. Add `--reverse` to the [six-grid check](README.md#verify-locally) to evaluate every valid stored remount vertex. The reverse check stops on a refusal instead of removing any row.

On the six published meshes the original gate refused one of 291,464 stored C vertices, w060 at row 83, column 308. The fifth HARMOS iteration recovered that case. The revised check accepted all 291,464. Maximum absolute B and C component discrepancies were 0.00001532 and 0.00001628 voxel. The largest Euclidean distance from an original A point was 0.000558 voxel. The nearest original point was 1.40556 voxels from the axis. These meshes do not test the exclusion zone. Synthetic tests cover near-axis, edge and mixed-batch failures. No dense inverse, physical accuracy, or guarantee for arbitrary point sets follows from these checks.
