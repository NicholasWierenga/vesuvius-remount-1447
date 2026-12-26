# Read a local PHerc1447 second-scan fit

`read_fit.py` evaluates a locally generated [ScrollRead Move](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/move.py#L193-L242) using NumPy and SciPy. The evaluator does not run registration, read scans or use PyTorch. The numerical inverse is an additional operation. Keep your archive and point files private.

```python
from read_fit import load

# For a local replay use the lock created alongside second.npz.
fit = load(lock="fit/PHerc1447/lock.json")
c_xyz = fit.forward(a_xyz)
a_recovered = fit.inverse(c_xyz)
print(fit.sha256)
```

For a separate trusted parameters file, use `load(path, expected_sha256=archive_digest)`. The digest is SHA-256 of the exact file bytes. It is checked before decoding. Without an expected digest or a lock, `load(path)` reports the computed hash but cannot authenticate the supplied file. Use `lock_sha256=` to pin a lock independently. The lock check verifies the site, upstream revision, settings hash of `preflight.json` beside the reader, and the local input, receipt and archive digests. Use `preflight=path` for a separately located plan. It does not audit access logs or independently verify the estimator.

The input and output arrays end in XYZ. A0 is the 8.640 µm grid of 20250521151220. C0 is the 8.139 µm grid of 20261223111419. Both use native level-zero voxel centers. The [catalog](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/scrolls.json#L46-L49) and [fit dispatch](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/cli.py#L349-L355) define which scan is first. The NPZ alone does not encode its scan identities. Do not multiply by the pitch ratio again or apply a half-voxel shift.

Internally the file uses ZYX. The direct map is Mx + b + u(x). The residual u is a trilinear sample of a reconstructed float32 grid with repeated boundary values. Its node spacing is the saved `apart` field. The checked inverse iterates x ← M⁻¹(y − b − u(x)) from the inverse affine and raises ValueError if a point fails the forward residual check. The default Euclidean tolerance is 0.00001 C0 voxel with up to 64 updates. A successful reverse query establishes a numerical preimage only. It cannot establish uniqueness, physical correspondence or valid scan coverage.

Run `python test_read_fit.py` for the synthetic checks.
