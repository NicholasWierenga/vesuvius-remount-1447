# Transfer categorical labels on the fine image grid

A training pipeline may have a D0 class volume and an image patch in the fine acquisition. For each image center, compute its F0 position, evaluate the full inverse registration and gather one nearest D0 category. Keep the output in the original image order. This operation preserves classes, including valid zero. It does not resample CT.

Use the [paired CLI](PAIR_USAGE.md) to compare the official and frozen maps on a single labeled crop. The script accepts a local NPY or Zarr array, an explicit origin for a crop, an optional ignored class, a private revision string via `--source-id` and a fresh NPZ output. A wrong origin changes every lookup. The separate [surface test](surfaces/evidence/summary.csv) reported worse bandpass texture under the fit. Inspect paired transfers before deciding which map to use. This is an array adapter, with no claim of full Villa training integration.

## Read a whole-grid array lazily

```python
from pathlib import Path
import numpy as np
from model841 import load_model
from paired_labels841 import iter_pairs

model = load_model(Path("model.json"))
labels = np.load("private-d0-labels.npy", mmap_mode="r", allow_pickle=False)
for region, pair in iter_pairs(labels, model, (1700, 3000, 3700), (96, 128, 128),
                               level=2, ignore_value=255):
    observed = pair.common
    review = pair.changed
    print(region, int(observed.sum()), int(review.sum()))
```

The coordinates above illustrate the calling convention. Use your actual F2 patch start and size, and a sentinel appropriate for your data. Each `region` is relative to the requested output start. The D0 annotation array must be ZYX. For a cropped D0 source also supply `source_origin_zyx`. The returned maps have independent masks. Only compare values at jointly valid cells.

The plain `nonlinear_labels.pull_labels` returns the full support taper. It expects a whole source array at zero origin and `image_shape0_zyx=(15121,30469,30469)`. Use `min_support` to request an explicit cutoff. The paired CLI keeps all in-bounds assignments under each map. Out-of-crop and ignored IDs remain invalid. Missing Zarr chunks raise an error unless the fill value itself is explicitly ignored. Sharded inputs require that same ignored fill or a reader supplying a validity mask. For true zero-valued background use stored zeros and a distinct missing sentinel. An unmarked, silently filled custom reader cannot distinguish absence.

The two address lists are combined before reading. A single logical slice is possible when the joint bounding box fits `--read-limit` (default 2,097,152 voxels). Larger boxes split recursively and can revisit the same chunk. Tiles restart gathering. A logical slice can span many physical chunks. The limit covers one requested slab, without bounding total memory or I/O.

## Check cost and fidelity

Start in `pherc841/` after the [first query](README.md#first-query). Replace the explicit prior path if your cache is elsewhere. The output directory is beside the repository.

```sh
python -c "from pathlib import Path; Path('../../pherc841-work').mkdir(parents=True, exist_ok=True)"
python demo.py --fast
python label_check.py --out ../../pherc841-work/single-check.json
python bench_paired.py --model model.json --prior cache/pherc841/records/map_transform.json --out ../../pherc841-work/paired-check.json
```

All three use generated integer markers. No scans or real annotations are needed. The [paired benchmark](evidence/paired.json) tests 32³ output patches, compares every address and then exercises known zero and ignored IDs. One CPU thread, three warm repeats, median milliseconds excluding setup. Timings depend on hardware and location.

| Level | Separate pulls | Paired direct | Paired bounded | Separate → paired marker voxels |
|---|---:|---:|---:|---:|
| F0 | 443.7 | 390.4 | 25.2 | 1,458 → 729 |
| F2 | 451.8 | 503.2 | 52.6 | 70,785 → 35,937 |

Each example used one paired slice instead of two separate slices. Paired direct was slower on F2. Most of the time reduction came from the bounded address calculation. All 131,072 address slots and all ignored-value decisions matched independent calls. A [second benchmark](evidence/labels.json) checked six 64³ patches with 1,572,864 positions, including masked IDs. The fast method used 32,973 grid nodes and 15,588 direct fallbacks. No categorical or validity difference was observed.

## Why the shortcut works

Use this shortcut only with the unmodified supplied model. For other mappings call the direct reader. The official inverse radial deformation has an interpolation error bound from the distances between the patch and its control points. The survey correction is a cubic displacement multiplied by a cubic support field. First and second coefficient differences bound its gradient and Hessian. The fitted coefficient norms stay below the threshold for radial saturation.

Let C(x) = x + v(x) be the correction, T the published F0 → D0 map and X the solved D0 position at a random corner, with probabilities given by trilinear interpolation. The signed gradient norm bound L is below one. If b bounds the interpolation error of T, H bounds the Hessian of v and V bounds the coordinate variance of X, the position error is at most `(b + H V / 2) / (1 − L)` in real arithmetic. The curvature term follows by Taylor expansion about the interpolated point. The variance bound sums one quarter of the squared maximum mapped edge length along each varying axis using the Efron–Stein inequality. The implementation allows extra error for inversion tolerance and floating-point rounding.

Where the bound can reach a half-voxel class boundary, the exact point routine is called again. Tests force crossings for both the official radial term and the fitted field. Padded patches also use the direct route. This is an address guarantee under the stated assumptions. It does not validate annotation correctness or guarantee that different papyrus layers correspond.
