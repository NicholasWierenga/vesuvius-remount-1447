# PHerc.841 registration weights

## Point mapping

```python
from pathlib import Path
import numpy as np
from model841 import load_model

model = load_model(Path("model.json"))
d0 = np.array([[3500., 3500., 14500.]])  # illustrative XYZ
f0 = model.forward(d0)
back = model.inverse(f0)
support = model.support(d0)
```

Use absolute level-zero voxel centers in XYZ order, as finite N × 3 arrays. D0 is the survey volume `20250821151531`. F0 is the fine volume `20260319124803`. For fine level 2, use `(f0 + 0.5) / 4 - 0.5`. Forward applies the survey correction before the full official R2 survey-to-fine map. Reverse applies the published fine-to-survey map, then numerically inverts the same correction. The two official directions are separate approximations, so a round trip can have residual error.

Supply the [official R2 record](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json) as `prior_path` or place a verified `prior.json` beside the index. Otherwise the reader looks for `records/map_transform.json` below `PHERC841_CACHE`, defaulting to `Path.cwd() / "cache" / "pherc841"`. The loader checks the numerical R2 parameters locally.

## Provenance

The fixed fit uses 1,513 accepted matches from 2,268 training attempts. It uses an isotropic Matérn 3/2 kernel with length 768 D0 voxels and diagonal variance `0.5 * clip((0.9/NCC)**4, 0.25, 8)`. The deployed correction uses cubic spline coefficients spaced 160 voxels apart and a separate smooth support grid. The correction is capped at three survey voxels. Outside support the official map is unchanged.

The five plain JSON files total 8,340,197 bytes. The [index](model.json) records each component's shape, byte count and SHA-256 with LF line endings. There is no training-position list. The support grid still reflects calibration coverage.

| Artifact | SHA-256 |
|---|---|
| Deployment index, LF | `80fdf9729ec20fef60b20cc2bb4c89374d1192d1a217e29b175967f1d8492879` |
| Official full R2 record | `61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323` |

## Verification and limits

Run `python -m pytest -q tests/test_weights.py` offline. The checks include seven fixed known answers among 14 seeded synthetic positions, independent cubic basis sums and byte-identical repacking. They require no CT or R2 record.

A separate release check compared both grids and all deployment scalars to the frozen predictor. Forward, reverse at the mapped positions and support agreed bit for bit for 34,564 generated D0 queries. Of these, 12,480 had zero support, 17,581 partial and 4,503 full. Reverse also agreed for 4,311 separately generated F0 queries. These checks measure conversion fidelity on the tested environment. They do not repeat training or measure anatomical accuracy.

The assessment sampled a restricted survey region, with block centers in X [1280, 5888), Y [1536, 5888), Z [12800, 16640) and additional spatial exclusions. Support tapers to zero unless at least three distinct calibration sites lie within 1,280 survey voxels. Positive support is a geometric weight. It does not guarantee in-bounds tissue, sheet identity or validity elsewhere in the volume.
