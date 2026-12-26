# Where the transferred vertex falls through the sheet

After mapping a mesh point to the other acquisition, a researcher samples a stack through the papyrus. Even a small depth error can shift which part of the stack is centered. We used CT signal along the local sheet normal as a separate check on six real grids. The original mesh is in frame A and the destination is C.

**132 of 513** usable vertices were over half a destination voxel from the fitted signal match with the prior-map average. The supplied two-stage route brought that number to **60**. Of the 132, 92 moved inside the threshold and 40 remained outside. Twenty other points moved the wrong way. The HARMOS → direct hybrid ended with 56 outside. The threshold is a descriptive check, not a validated tolerance for ink or layer identity.

![Discrepancy distribution, all six grid rates and two measured match curves for surface points](normal.png)

The lower-left plot shows the median of the paired changes and the lower-right plot a median within the losses. The site IDs 411 and 68 index the [vertex manifest](sites.json). They are examples of fractional shifts. Each curve is the measured correlation between the original profile and the target bundle translated along the shared normal. The dashed line marks the sub-step peak. Orange and teal show the predicted displacement. Zero lies at the average of the two previous public maps. The plots zoom in on the middle ±1.5 voxels of the full ±4 search.

## Results in 8.139 µm C voxels

| Route | Median | P90 | Above 0.5 | Wins / losses vs prior mean | Median profile r |
|---|---:|---:|---:|---:|---:|
| ckchmod | 0.291 | 0.756 | 132 | 250 / 263 | 0.9593 |
| scroll-relink | 0.322 | 0.817 | 152 | 203 / 310 | 0.9585 |
| Prior mean | 0.281 | 0.748 | 132 | — | 0.9618 |
| Supplied A → B → C | 0.201 | 0.518 | 60 | 337 / 176 | **0.9664** |
| HARMOS A → B plus supplied B → C | **0.188** | **0.509** | **56** | 339 / 174 | 0.9659 |

| Segment | Accepted / attempted | Prior mean above 0.5 | Two-stage above 0.5 | Two-stage wins / losses |
|---|---:|---:|---:|---:|
| Grid 1 · 20250702235910 | 42 / 42 | 8 | 2 | 33 / 9 |
| Grid 2 · 20250703025628 | 102 / 102 | 29 | 12 | 68 / 34 |
| Grid 3 · 20250703034159 | 104 / 106 | 28 | 10 | 69 / 35 |
| w058 | 93 / 98 | 23 | 7 | 59 / 34 |
| w060 | 85 / 87 | 23 | 16 | 50 / 35 |
| w062 | 87 / 92 | 21 | 13 | 58 / 29 |

## How to interpret this check

The [protocol](PLAN.md) was written after the earlier free-space results, before scoring this follow-up. The 527 vertices come from distinct 256³ source neighborhoods with no repeated 64³ source or target blocks and no reused block from the earlier calibration, development or evaluation lists. Some are close to them. Sixteen A blocks, 74 estimated B blocks and 70 C blocks directly neighbor an earlier block. The six grids can overlap. The selected sample spans original Z 3037–14481. It does not establish accuracy on the rest of the scroll.

- Fourteen profiles were excluded by rules shared across all methods. Six had low source contrast, three had a zero-valued A interpolation corner with nonzero weight, two peaked on the search boundary, two were weak and one was ambiguous. All CT blocks were present. Conservatively, `missing` includes any zero contributing corner even if an interpolated sample would be positive.
- The reference uses only the shared search bundle. The initial center comes from the prior mean. The direction is the cross product of two transformed in-plane vectors. A quadratic fit to the local maximum estimates fractional lag. All five route projections were inside the search interval on usable vertices.
- The score is a **one-dimensional projection** of the mapped displacement. The correlation column interpolates the same Pearson curve at that projection. It does not measure the actual target intensity at each map's full XYZ position. Lateral error, local curvature or repetitive structure can invalidate this approximation. See the separate [common-grid 3D test](../presentation/EVIDENCE.md#intensity-agreement-on-a-common-grid).
- A second implementation reconstructed all 527 selections using the original source grids. It used an inverse-transpose normal and explicit interpolation at all eight corners. Reference statuses matched, and all summary values agreed to within 0.000001.

**Stored vertices and rendered pixels differ.** The local frame here needs the center and its four axial neighbors. A bicubic renderer can need additional neighbors. The illustrated loss at ID 68 has a missing diagonal neighbor and lacks exact UV support in the native sampler. It is a real stored vertex. The median example at ID 411 has both kinds of support. Both are retained under the fixed sampling rule. Use the raster and support masks together when comparing a rendered output.

## Reproduce the profile panel

Run after the [comparison download and source grid setup](../REPRODUCE.md) from the checkout root. The first command rechecks sampling using only pinned public maps and the source grids. The second reads the shipped sites, fetching and caching one source and one target block per point. The figure uses the released score table plus four cached blocks. Use fresh output paths.

```sh
python surface/panel.py --samples ../source-grids --cache data --out ../vertex-list.json
python surface/scoring.py --cache data --out ../vertex-replay
python surface/figure.py --cache data --out ../normal.png
```

Check IDs and row/column order against [sites.json](sites.json). Software may change floating-point serialization. [Per-vertex errors and failures](scores/profiles.csv) · [All 35 rows by segment and method](scores/summary.csv). These plots and measurements derive from PHerc. 1447, Vesuvius Challenge, ESRF and Biblioteca Nazionale di Napoli. [Source credits and CC BY-NC 4.0 terms](../DATA.md).
