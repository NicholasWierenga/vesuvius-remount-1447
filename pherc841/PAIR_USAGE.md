# Which transferred labels should I re-inspect?

Compare a previous transfer made with **A**, the full nonlinear official R2 map, against **B**, the same R2 map with the frozen D0 correction. Start from the same original D0 labels and reproduce the earlier F grid, crop and unknown-value policy. Both methods map each F voxel center back to D0 and select the nearest categorical ID with `floor(x + 0.5)` per axis.

## Try a synthetic crop

From `pherc841/` with Python 3.12, NumPy and SciPy, obtain the pinned registration once. If you already have it, pass its path to `--prior` and use an existing private directory for the toy files. Adding `--source path/to/transform.json` to the first command uses a local original offline. The example writes new files under `../../pherc841-work/pair841/`, beside the repository. If you skip the download, create this private folder first or substitute an existing private directory.

```sh
python get_prior.py --out ../../pherc841-work/pair841/prior.json
python -c "import numpy as np; a=np.indices((32,32,32))[2].astype(np.uint8)%3; a[:,::3,:]=255; np.save(open('../../pherc841-work/pair841/toy.npy','xb'),a)"
python paired_labels841.py --prior ../../pherc841-work/pair841/prior.json --model model.json --labels ../../pherc841-work/pair841/toy.npy --source-origin-zyx 14570 2990 3760 --level 0 --start-zyx 7000 12000 15000 --shape-zyx 8 16 16 --ignore-value 255 --out ../../pherc841-work/pair841/pair.npz
```

For **your own crop**, run the last command with your local 3D integer or Boolean `.npy`, the absolute **D0** index of its first cell in scan `20250821151531`, and a fresh output path. Set start and shape in **F** scan `20260319124803` at level 0 (default) or 2. All array axes and CLI triples are **ZYX**. Omit `--ignore-value` if all IDs are meaningful. The CLI defaults to 64 × 64 × 64 and allows up to 262,144 output cells. Use `iter_pairs` for larger regions. Add `--direct` to check a patch with pointwise mapping.

## Read the comparison

```python
import numpy as np

with np.load("../../pherc841-work/pair841/pair.npz", allow_pickle=False) as p:
    a, b = p["official_valid"], p["candidate_valid"]
    common = a & b
    changed = common & (p["official"] != p["candidate"])
    assert np.array_equal(changed, p["changed"])
    print("changed, common, A only, B only",
          changed.sum(), common.sum(), (a & ~b).sum(), (b & ~a).sum())
    review_zyx = np.argwhere(changed)  # relative to --start-zyx
```

The toy gives **36, 1024, 0, 79**. Each validity mask records whether that transfer could read a usable D0 value for an in-bounds F cell. A zero ID can be valid. Ignore zero-filled entries wherever the corresponding mask is false. The masks do not test model confidence.

Prioritize the changed cells for review against the original annotation. Divide `changed_on_common` by `common` only when the latter is positive. Check one-sided coverage separately for crop edges or ignored IDs. If no cells are shared, the patch cannot establish agreement. Different source voxels may carry identical IDs. Counts describe sensitivity to the map and cannot establish which transfer is correct. Keep labels and results private.
