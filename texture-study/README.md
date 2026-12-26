# Fixed-position texture on six PHerc1447 surfaces

**The remount tracks local CT texture more closely with the direct B→C field.** Across the six surfaces, mean bandpass correlation with the original scan was **0.6465** for the coordinate average of the two public A→C transfers, **0.7110** for full ScrollPhase, and **0.7149** for HARMOS followed by the same direct B→C field. The hybrid had the highest mean on all six meshes.

This check compares image texture at fixed locations. It estimates neither physical ground-truth displacement nor ink legibility. There is no search for an improved position, no local refitting and no use of ink labels.

[Protocol fixed before scoring](PROTOCOL.md) · [All numeric results](summary.json) · [Credits and terms](NOTICE.md)

## What was compared

A is the original 116 keV volume 20250521151220. B is a sharper reconstruction of the same acquisition, 20261223155235. C is the 99 keV remount 20261223111419. At each source vertex, the comparison samples the same 9 × 17 × 17 grid in physical space. Every location is transformed individually. The five columns use, in order, the full inverse scroll-relink spline, the forward ckchmod spline, the arithmetic mean of those two target coordinates, ScrollPhase from A, and HARMOS from A followed by ScrollPhase from B.

| Original mesh | scroll-relink | ckchmod | Public mean | ScrollPhase | Hybrid |
|---|---:|---:|---:|---:|---:|
| 20250702235910 | .63633 | .62631 | .63900 | .71416 | .71664 |
| 20250703025628 | .66195 | .65609 | .67482 | .73830 | .74666 |
| 20250703034159 | .63965 | .62006 | .64391 | .70727 | .71096 |
| 20260928183143 w058 | .63544 | .63191 | .64573 | .70884 | .71321 |
| 20260928183144 w060 | .62388 | .62095 | .63383 | .69460 | .69792 |
| 20260928183145 w062 | .62779 | .63163 | .64168 | .70297 | .70411 |
| **Equal-mesh mean** | **.63751** | **.63116** | **.64649** | **.71102** | **.71492** |

Each cell is the mean of 256 zero-shift normalized cross-correlations (NCC). A fixed bandpass in the two tangent directions attenuates broad sheet structure. The 9 depth planes pass through this filter separately. One correlation uses all 9 × 11 × 11 interior samples. The full calculation used **1,536 stored vertices** and **3,995,136 spatial samples per route**. Every selected patch had full support under every method. Higher values indicate more similar local texture.

### Paired uncertainty

| Full ScrollPhase minus | Mean difference | Simultaneous 95% band |
|---|---:|---:|
| scroll-relink | +.07352 | +.06445 to +.08258 |
| ckchmod | +.07987 | +.07192 to +.08781 |
| Public mean | +.06453 | +.05763 to +.07143 |
| HARMOS then the direct field | −.00389 | −.00525 to −.00254 |

The four bands use the maximum absolute standardized deviation across the prespecified contrasts, with 2,000 paired resamples of occupied 256³-voxel A cells. All observations from the same physical cell share a resampling weight, including those on different meshes. This preserves the equal weight of the six mesh means. Of 548 cells, 262 occurred on multiple meshes. There was no missing-mesh draw. The sites are spatially correlated and the surfaces are from one scroll. These are conditional intervals for the sampled areas.

- At 512³ the bands for the public mean and hybrid were respectively [+.05698,+.07208] and [−.00538,−.00241]. Equal weighting of unique 256³ cells gave +.06186 and −.00459. Leaving out one mesh at a time kept the public-mean contrast between +.06240 and +.06528.
- The stricter separation check retained 1,208 centers. Its contrasts were +.06396 [+.05595,+.07196] against the public mean and −.00355 [−.00509,−.00201] against the hybrid.
- With no bandpass, original-source correlation was .88701 for the public mean, .90853 for ScrollPhase and .90859 for the hybrid. With a depth average before filtering the means were .67670, .73840 and .74183.
- Using B sampled through HARMOS as the source instead gave .66312, .74988 and .75967 for the main texture measure. That secondary check shares the A→B step with the hybrid and the same acquisition as A. It cannot serve as an independent replication.

## Six fixed sections

![Source A and two mappings onto C, at the first selected site of each mesh](sections.png)

Each column group shows the original scan above the remount sampled with the public coordinate average and with ScrollPhase. These are the first preselected sites, including subtle examples. No image was selected for apparent improvement. The labels identify indices in the geometry candidate list. Spatial parity is calculated from XYZ coordinates, independently of the displayed index. Ticks indicate the center. The 3.456 µm interpolated spacing is for display only. Native voxel pitches are 8.64 and 8.139 µm. See [attribution, resampling and CC BY-NC 4.0 terms](NOTICE.md).

## Sampling and checks

The 93,736 candidates have an oriented central stencil and lie in even A cells at least 16 voxels from their faces. This partition is separate from the odd-cell profile study. A site survives only if its mapped centers in all applicable frames are more than 64 native voxels in maximum-coordinate distance from nominal centers in the registration manifests. Both intermediate B positions and all five C routes enter this shared screen. It accounts for attempted training, development, evaluation, reserve and additional calibration blocks. Of 88,179 survivors, the fixed seeded sampler selected 256 per mesh, cycling over occupied cells before taking more from the same cell.

Separation does not imply independence from all fitting data. Nine selected centers were within 64 voxels of at least one published comparison-map landmark. Other unpublished training support may overlap. Cross-mesh checks found 13 pairs sharing some source interpolation corners, all inside the same resampling cells. Image agreement can also be affected by smoothing, scan physics, shared structure or textureless regions. The test complements the field and reader checks.

An independent interpolation and convolution calculation on 12 prespecified sites reproduced all 360 checked scores to within 3 × 10⁻¹⁵. An independent resampling calculation reproduced 179 primary statistics to within 3 × 10⁻¹³. Both checks used the same underlying CT bytes. AI coding agents implemented and tested this analysis. It has not received independent human technical review.

## Reproduce on CPU

Use a trusted Remount 1447 checkout with the frozen calibration and manifests. Python 3.12 and the pinned dependencies in [requirements.txt](requirements.txt) were tested. From this directory, assuming it is a direct child of the checkout and the private workspace is outside it, run the following PowerShell example.

```powershell
python -m pip install -r requirements.txt
$env:SURFACE_MANIFESTS = (Resolve-Path ..).Path
python -B -m pytest -q -p no:cacheprovider .
python -B run_image.py --registration .. --work ../../texture-local --fetch
```

If kept separately, pass the checkout root to `--registration` and the manifest environment variable. `--fetch` explicitly enables anonymous HTTPS reads of public meshes, three reference calibrations and required CT cube ranges. A clean cache needs approximately 4.7 GB of CT data and 0.67 GB for local coordinates, plus software and working files. Allow at least 7 GB free. Only the specified working area and optional writable `--cache` receive outputs. Reduce network concurrency with `--workers`. No GPU, accounts, training or paid services are used.

Later runs can omit `--fetch` with a complete cache. For previously downloaded cubes supply `--parent-data` pointing to a read-only registration cache and/or `--ink-chunks` pointing to a read-only reader chunk directory. Keep the writable CT cache separate from both. Verified source coordinates, targets and all sampled intensity arrays stay local. The regenerable deliverables are `evaluation/summary.json` and `evaluation/sections.png`. Do not publish the scratch directory.
