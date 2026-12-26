# Native PHerc1447 coordinate adapter

Use this script for a frozen `scrollread fit PHerc1447 second` archive. Its input is the original 116 keV scan A, volume 20250521151220 at 8.640 µm. Its output is the second 99 keV scan C, volume 20261223111419 at 8.139 µm. Both use native level-zero voxel centers. The sharper 116 keV reconstruction is a different source.

The numeric archive lacks scan IDs and a direction tag. Obtain a trusted SHA-256 for this specific run separately. Computing a digest from an unidentified local file cannot establish its provenance.

## Offline use

From the directory containing the adapter, use Python 3.12, Git, NumPy and SciPy. The synthetic checks used NumPy 2.5.5 and SciPy 1.18.1. Point `--source` at a local Git repository containing [scrollread f167a1d](https://github.com/phantom755/scrollread/tree/f167a1db886796084370361e2ea4011c3ff731ba). The first command uses synthetic controls. The second validates the supplied archive, constructs the field and prints aggregate geometry only.

```sh
python -B test_native_scrollread.py --source ../scrollread
python -B native_scrollread.py --source ../scrollread --fit ../private/second.npz --sha256 "$FIT_SHA256"
```

```python
from native_scrollread import load_native

move = load_native(checkout, fit_path, expected_sha256=trusted_digest)
target_zyx = move(source_zyx)
target_xyz = move.forward_xyz(source_xyz, valid=source_mask)
flags = move.flags_xyz(source_xyz, valid=source_mask)
```

Pass real coordinate arrays of shape `(..., 3)`. The validity mask is optional and must be Boolean with the same leading shape. Mask holes explicitly. Masked outputs are three NaNs. A negative or nonfinite value on an unmasked input raises an error. Supply the actual surface mask for ambiguous values such as zero. The adapter preserves floating-point coordinates without rounding or clipping source or target positions to a scan. Check bounds and CT support separately for every comparison.

## What executes

The script uses local `git cat-file` with lazy fetching disabled and verifies the SHA-256 of the entire [move.py source](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/move.py#L193-L241). It compiles only the original `Move.__init__` and `Move.__call__` method bodies with their original NumPy and SciPy dependencies. This avoids importing the scan reader, PyTorch, fit routines, mesh writer and generic loader. The working tree is never imported. The numerical archive is checked before construction, with pickle disabled. The accepted form contains finite float64 matrix, shift, places and moves, plus scalar integer apart of 256. For this study the reader caps compressed and uncompressed sizes at 4 MiB each and the lattice at 131,072 nodes.

The archive stores fixed observations. Native construction reconstructs the displacement lattice using local linear radial basis interpolation with smoothing 5 and up to 40 nearest controls. It uses float32 node displacements. Node spacing of 256 A voxels is distinct from the registration's block spacing. Native evaluation returns float64 ZYX and adds the interpolated C-voxel displacement to `p @ matrix.T + shift`. No additional pitch, offset, turn, inversion or mesh-step factor is needed. The XYZ convenience function only reverses the coordinate axis before and after evaluation.

## Diagnostics

`flags(zyx)` and `flags_xyz(xyz)` return uint8 masks. These flags describe the interpolation lattice. They never remove a mapped point.

| Bit | Meaning |
|---:|---|
| 1 | The displacement was extended from the nearest lattice boundary. The affine term uses the original coordinates. |
| 2 | A positive interpolation weight touches at least one node forced to zero because the nearest control is at least six lattice spacings away. |
| 4 | All positive weights touch such forced-zero nodes. Bit 2 is also set. |
| 8 | The point is masked, negative or nonfinite. Other bits are unset. |

A true zero displacement at a supported node does not trigger bit 2. A corner with exactly zero weight does not contribute. Neither lack of these warnings nor agreement between two field evaluators establishes registration accuracy.

The adapter and synthetic tests were prepared by AI coding agents. The separately supplied implementation is by the [scrollread contributors under MIT](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/LICENSE). Keep archives and scan data private.

## Native coordinate and boundary check

For [scrollread f167a1d](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/move.py#L193-L241), call `Move` directly on level-zero **ZYX** source coordinates. A is the original 116 keV scan and C the 99 keV second scan. Keep integer voxel centers and fractional query coordinates unchanged. The half-integer control locations come from the fitted blocks. They imply no extra offset for new queries. Supply no additional pitch conversion.

| Frame | Inclusive center range in Z, Y, X |
|---|---|
| A, 20250521151220 | 0…24296, 0…8342, 0…8342 |
| C, 20261223111419 | 0…23877, 0…8731, 0…8731 |

Require a valid source mask and finite coordinates within each closed interval before mapping. Check the output against C independently. **A finite result cannot establish valid coverage.** Raw Move produced finite outputs for all finite out-of-range probes and the all-minus-one sentinel. Only 4 of 27 combinations of low, middle and high A centers mapped inside C. Reject missing data explicitly and keep failed queries in coverage counts. Never clip a mapped point to a scan boundary. Nearest extension applies only to the displacement field. Of 57,120 lattice nodes, 9,801 were forced to zero displacement by the native distance rule.

After verifying the two supplied digests and archive structure, an AI agent evaluated the original `Move.load` and `Move.__call__` with no convenience wrapper. Explicit eight-corner interpolation of the native field and direct affine evaluation agreed exactly on the 4,515 controls, their adjacent lower integer centers, all lattice nodes and the 27 extreme-grid probes. Moving one source index in either direction along each axis at the lower integer centers changed target position by 1.057–1.073 C voxels. These checks test coordinate conventions and field evaluation. They do not measure CT alignment or sheet identity.
