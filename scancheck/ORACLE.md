# Independent check of the PHerc1447 A-to-C transform

[scrollread_oracle.py](scrollread_oracle.py) is an independent evaluator for the displacement archive described by [scrollread move.py at f167a1d](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/move.py). No scan data, fitted coefficients or competitor code are bundled here. This check tests agreement with an existing transform. It cannot establish physical registration accuracy.

## Coordinates

Use native level-zero sample centers throughout. A is 20250521151220 and C is 20261223111419. The matrix, translation, control positions and shifts in the archive are ZYX. For an XYZ input, reverse the coordinates to ZYX, evaluate the affine plus the shift and reverse the result once. There is no extra pitch multiplier or half-pixel offset at this step. The mapped surface object may round output to float32. This comparison uses direct, unrounded coordinate calls.

## Independent local evaluation

For pitch h, the lattice begins at the componentwise minimum control coordinate less h. Its shape is the ceiling of (maximum + 2h - origin) / h. Only the vertices needed by the queried interpolation cells are evaluated. A node whose nearest control is at least 6h away has zero displacement. This strict cutoff applies to nodes, not directly to query points. Otherwise, choose the k nearest controls where k is the smaller of 40 and the number available. Query exactly k from SciPy KDTree and then sort the selected indices. Asking for one extra neighbor can change membership at a tied boundary. A separate query counts those ties.

At a lattice node u, define D[i,j] as the Euclidean distance between the selected positions and r[i] as the distance from u to position i. The negative-distance kernel, smoothing 5 and constant polynomial yield the following evaluation-weight system.

```text
[ 5I - D   1 ] [ w  ]     [ -r ]
[   1^T    0 ] [ mu ]  =  [  1 ]
```

The displacement at u is the weighted sum of the selected stored shifts using w. The augmented matrix is symmetric. Consequently this single dual solve applies to all three components without computing each output's interpolation coefficients. The code checks that the weights sum to one within 1e-8. The numerical oracle does not call the native mapper, SciPy RBFInterpolator or ndimage.map_coordinates to evaluate the field.

Round each lattice shift to float32, linearly weight the eight nearest cell vertices in double precision, round that interpolated displacement to float32 and add it to the double-precision affine result. Clamp the **lattice lookup only** at the nearest field boundary. A query beyond this boundary can have a nonzero boundary displacement. The final mapped coordinate is never clipped to the scan. A valid trilinear footprint lies in [0, size - 1] on every axis, including the exact final center.

## Reuse

Supply the separately loaded native adapter and the independently pinned move archive. An external caller provides all query populations. Reuse the same oracle object over batches for an audit of unique visited nodes.

```python
from scrollread_oracle import load_oracle, compare_xyz

oracle = load_oracle(fit, expected_sha256=sha256)
receipt = compare_xyz(native, oracle, source_xyz)
node_counts = oracle.systems()
```

The comparison covers every supplied nonnegative finite coordinate. It fails if any component differs by more than 1e-5 C voxels, with no relative tolerance, or if target-grid support differs. The caller must exclude true missing-geometry placeholders explicitly. The separate coordinate evaluator accepts a Boolean validity mask matching the input leading shape. A masked row returns three NaNs. The diagnostics report extrapolation and physical support independently, without removing points from scoring.

| Flag | Meaning |
|---:|---|
| 1 | Outside the correction lattice |
| 2 | At least one positively weighted corner was forced to zero |
| 4 | Every positively weighted corner was forced to zero, also setting 2 |
| 8 | Missing, negative, nonfinite or explicitly masked source |

A zero displacement estimated from controls does not trigger bits 2 or 4. Node counters describe unique lattice vertices visited by the implementation, including neighboring vertices with zero weight. Point flags consider only strictly positive interpolation weights.

The [synthetic tests](test_scrollread_oracle.py) cover an affine-only archive, axis order, shape and mask handling, closed grid endpoints, one analytically solvable two-control case, strict six-pitch cutoff, edge extension, 40-neighbor ties, a separate dense primal implementation with an independently interpolated synthetic lattice and a failure case at large coordinate magnitudes. The inputs are generated in memory or in a temporary test directory.
